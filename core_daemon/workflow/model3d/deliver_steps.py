"""Delivery stage nodes of the 3D modelling graph.

Nodes (in order):
    arc -> repair -> retopo -> bake -> lod -> collider -> qa -> pack -> engine
                               ^--------------------------| (at most 2 rounds)

Every node returns only the state keys it changes, writes all output into
`gates.context().new_dir()`, never mutates its inputs, and calls existing daemon
modules (`store`, `delivery_audit`, `geometry_repair`, `deliver`, `engine_lods`,
`collider_decomp`, `stage_quality`, `material_process`, `joints`, `game_bundle`,
`publish`) rather than duplicating their logic.
"""

from __future__ import annotations

import base64
from copy import deepcopy
from io import BytesIO
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import numpy as np
from PIL import Image

from ... import (
    collider_decomp,
    deliver,
    delivery_audit,
    engine_lods,
    game_asset,
    game_bundle,
    geometry_repair,
    joints as joints_mod,
    material_process,
    planner,
    production,
    publish as publish_mod,
    stage_quality,
)
from ...i18n import tr
from ...motion_edit import _dump_glb, _get_buffer_bytes, _load_glb, _read_accessor
from ...store import Problem, file_digest
from . import fbx_artifact
from .plan import asset_type_of
from .. import gates
from . import delivery_checks, lod_checkpoint, master_source
from ..types import Doubt, InterruptRequest, ResumeDecision
from .state import Model3DState

logger = logging.getLogger(__name__)

MAX_QA_REWORK = 2
_VALID_PACK_ENGINES = ("generic", "unreal", "unity", "godot", "blender")
_PUBLISH_ENGINES = ("godot", "unity", "unreal", "blender")
_PROJECT_COPY_IGNORE = (
    "Library",
    "Temp",
    "Obj",
    "Logs",
    "Intermediate",
    "Saved",
    "DerivedDataCache",
    "Binaries",
    ".git",
    ".godot",
)


# ---------------------------------------------------------------------------
# Shared pure helpers (state reading, budget, GLB inspection, filtering)
# ---------------------------------------------------------------------------

def _safe_name(raw: str | None, fallback: str = "Asset") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", str(raw or fallback)).strip("_")[:48]
    return cleaned or fallback


def _effective_budget(state: Model3DState) -> dict[str, Any]:
    """Merge `deliver.resolve_budget` defaults with any explicit budget fields on state."""
    from .plan import asset_type_of

    raw = state.get("budget") or {}
    platform = raw.get("platform") or state.get("platform") or "pc"
    category = raw.get("category")
    if not category and asset_type_of(state) == "organic_character":
        category = "character"
    base = deliver.resolve_budget(category, platform)
    merged = dict(base)
    for key in ("maxTriangles", "texMax", "texelDensity", "colliderMaxFaces", "maxRetopoRetries"):
        if raw.get(key) is not None:
            merged[key] = int(raw[key])
    for key in ("quadRatioMin", "retopoBudgetBumpFactor", "maxIsoScoreDrop"):
        if raw.get(key) is not None:
            merged[key] = float(raw[key])
    if raw.get("lodLevels"):
        merged["lodLevels"] = [float(r) for r in raw["lodLevels"]]
    return merged


def _store_category(state: Model3DState) -> str:
    """Resolve store asset category from explicit structural `assetType` (never from prompt keywords).

    Uses valid `store.ASSET_CATEGORIES` values (`rigged_char` for characters, `scene_prop` otherwise).
    """
    from .plan import asset_type_of

    if asset_type_of(state) == "organic_character":
        return "rigged_char"
    return "scene_prop"


def _link_or_copy(src: Path, dst: Path) -> str:
    from .game_surface import link_or_copy

    return link_or_copy(src, dst)


def prune_superseded_intermediates(
    paths: list[str | Path],
    *,
    keep: list[str | Path] = (),
) -> dict[str, Any]:
    from .game_surface import prune_superseded_intermediates as _prune

    return _prune(paths, keep=keep)


def delivery_spec(state: Model3DState) -> dict[str, Any]:
    """Keep the approved game cap and the actual LOD targets with this revision."""
    from .plan import asset_type_of

    budget = _effective_budget(state)
    spec = {
        **{key: budget[key] for key in ("category", "platform", "maxTriangles")},
        "assetType": asset_type_of(state),
    }
    levels = (state.get("lods") or {}).get("levels") or []
    if levels and all(isinstance(level, dict) for level in levels):
        base = levels[0].get("triangles")
        targets = [level.get("target") for level in levels[1:]]
        if isinstance(base, int) and base > 0 and all(isinstance(t, int) and t > 0 for t in targets):
            spec["lodLevels"] = [1.0, *(round(min(1.0, t / base), 4) for t in targets)]
    return spec


def _latest_model_path(state: Model3DState, *, prefer: tuple[str, ...]) -> Path | None:
    """Return the first existing GLB path from the named delivery state blocks."""
    for key in prefer:
        block = state.get(key)
        if not isinstance(block, dict):
            continue
        raw = block.get("lod0Path") if key == "lods" else block.get("path")
        if raw:
            p = Path(str(raw))
            if p.is_file():
                return p
    return None


def _collect_declared_joints(state: Model3DState, store: Any = None) -> dict[str, dict[str, Any]]:
    """Collect declared joints from `components` (mapping placement names -> joint specs) or stored master joints."""
    if not state.get("components") and (state.get("master") or {}).get("recipePath"):
        master=state["master"]
        recipe=master_source.load_recipe(master,Path(master["path"]))
        if recipe and "joints" in recipe:
            return recipe["joints"]
    raw_joints: dict[str, dict[str, Any]] = {}
    components = state.get("components") or {}
    owners = (state.get("assembly") or {}).get("owners") or {}
    comp_to_nodes: dict[str, list[str]] = {}
    for node_name, cid in owners.items():
        comp_to_nodes.setdefault(str(cid), []).append(str(node_name))
    for cid, spec in components.items():
        if not isinstance(spec, dict):
            continue
        placements = spec.get("placements") or []
        if str(cid) not in comp_to_nodes:
            names = [str(p["id"]) for p in placements if isinstance(p, dict) and p.get("id")]
            comp_to_nodes[str(cid)] = names or [str(cid)]
    for cid, spec in components.items():
        if not isinstance(spec, dict):
            continue
        j = spec.get("joint")
        if not isinstance(j, dict) or not j.get("type"):
            continue
        for node_name in comp_to_nodes.get(str(cid), [str(cid)]):
            entry = dict(j)
            placement = next((p for p in spec.get("placements", ()) if p.get("id") == node_name), {})
            if placement.get("jointParent") or (placement and state.get("modulePlan") and placement.get("sizeYUp")):
                from ...assembly_constraints import _parent, joint_axis, parent_choices
                from .assemble import _placement_pivot
                origin = _placement_pivot(spec, placement) or placement["centerYUp"]
                if placement.get("jointParent") or entry.get("parent"):
                    entry["parent"] = _parent(origin, parent_choices(components, spec, placement))
                if entry["type"] != "fixed":
                    entry["origin"] = origin
                    if (state.get("modulePlan") or {}).get("jointAxes") == "local":
                        entry["axis"] = joint_axis(spec, placement)
                if entry["type"] == "spin" and entry.get("range") == [0, 360]:
                    entry.pop("range")
            parent = entry.get("parent")
            if parent and str(parent) in comp_to_nodes and str(parent) not in owners:
                entry["parent"] = comp_to_nodes[str(parent)][0]
            raw_joints[node_name] = entry
    # Assembly has already resolved the parent and world pivot separately
    # for each rotated/mirrored placement. Never copy its collision-limited
    # range back into the declaration being checked.
    checked = (state.get("interfaces") or {}).get("joints") or {}
    for record in checked.get("joints") or []:
        name = record.get("name")
        entry = raw_joints.get(name)
        if not entry or record.get("type") != entry["type"] or name not in owners:
            continue
        if record.get("parent") in owners:
            entry["parent"] = record["parent"]
        if entry["type"] != "fixed" and record.get("origin") is not None:
            entry["origin"] = record["origin"]
        if entry["type"]!="fixed" and record.get("axis") and (state.get("modulePlan") or {}).get("jointAxes")=="local":
            entry["axis"]=record["axis"]
        if entry["type"] == "spin" and entry.get("range") == [0, 360]:
            entry.pop("range")
    if not raw_joints and store is not None:
        master_id = (state.get("master") or {}).get("assetId") or state.get("sourceAssetId")
        if master_id:
            try:
                stored = store.joints(str(master_id))
            except Problem as exc:
                if exc.status != 404:
                    raise
                stored = []
            for rec in stored or []:
                if isinstance(rec, dict) and rec.get("name") and rec.get("type"):
                    item: dict[str, Any] = {"type": rec["type"]}
                    if rec.get("parent") is not None:
                        item["parent"] = rec["parent"]
                    if rec["type"] != "fixed":
                        if rec.get("axis") is not None:
                            item["axis"] = rec["axis"]
                        if rec.get("origin") is not None:
                            item["origin"] = rec["origin"]
                        rng = rec.get("declaredRange") or rec.get("range")
                        if rec["type"] != "spin" and rng is not None:
                            item["range"] = list(rng)
                    raw_joints[str(rec["name"])] = item
    return raw_joints


def _thin_node_names(state: Model3DState, gltf: dict[str, Any]) -> set[str]:
    """Return all GLB node names belonging to components marked `thin=True`."""
    components = state.get("components") or {}
    thin_cids: set[str] = set()
    thin_pids: set[str] = set()
    for cid, spec in components.items():
        if not isinstance(spec, dict) or not spec.get("thin"):
            continue
        thin_cids.add(str(cid))
        for pl in spec.get("placements") or []:
            if isinstance(pl, dict) and pl.get("id"):
                thin_pids.add(str(pl["id"]))
    if not thin_cids:
        return set()
    owners = (state.get("assembly") or {}).get("owners") or {}
    prefixes = tuple(f"{token}__" for token in (thin_cids | thin_pids))
    matched: set[str] = set()
    for _, node, _, _ in delivery_audit._instances(gltf):
        name = str(node.get("name") or "")
        if not name:
            continue
        owner = str(owners.get(name) or "")
        if owner in thin_cids or name in thin_cids or name in thin_pids or (prefixes and name.startswith(prefixes)):
            matched.add(name)
    return matched


def _estimate_quad_ratio_from_tris(points: np.ndarray, faces: np.ndarray) -> tuple[int, int]:
    """Estimate (paired_quads, unpaired_tris) by greedy coplanar convex edge pairing."""
    n_f = len(faces)
    if n_f == 0:
        return 0, 0
    span = float(max(np.ptp(points, axis=0).max(), 1e-6))
    weld_eps = max(span * 1e-5, 1e-6)
    _, first_idx, weld = np.unique(
        np.rint(points / weld_eps).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    weld = weld.ravel()
    wpts = points[first_idx]
    wtris = weld[faces]
    n_w = len(wpts)

    a, b, c = wpts[wtris[:, 0]], wpts[wtris[:, 1]], wpts[wtris[:, 2]]
    normals = np.cross(b - a, c - a)
    lens = np.linalg.norm(normals, axis=1)
    valid_f = lens > 1e-12
    normals[valid_f] /= lens[valid_f, None]

    e01 = np.sort(wtris[:, [0, 1]], axis=1)
    e12 = np.sort(wtris[:, [1, 2]], axis=1)
    e20 = np.sort(wtris[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    f_idx = np.tile(np.arange(n_f, dtype=np.int64), 3)
    ekey = all_e[:, 0] * n_w + all_e[:, 1]
    order = np.argsort(ekey)
    _, starts, counts = np.unique(ekey[order], return_index=True, return_counts=True)
    man = np.flatnonzero(counts == 2)
    if len(man) == 0:
        return 0, n_f

    cos_limit = math.cos(math.radians(15.0))
    candidates: list[tuple[float, float, int, int]] = []
    for mi in man:
        s0 = int(starts[mi])
        i0, i1 = int(order[s0]), int(order[s0 + 1])
        fa, fb = int(f_idx[i0]), int(f_idx[i1])
        if fa == fb or not (valid_f[fa] and valid_f[fb]):
            continue
        dot_n = float(np.dot(normals[fa], normals[fb]))
        if dot_n < cos_limit:
            continue
        u, v = int(all_e[i0, 0]), int(all_e[i0, 1])
        # Opposite vertices must lie on opposite sides of the shared diagonal (convex quad).
        opp_a = [int(x) for x in wtris[fa] if int(x) not in (u, v)]
        opp_b = [int(x) for x in wtris[fb] if int(x) not in (u, v)]
        if len(opp_a) != 1 or len(opp_b) != 1 or opp_a[0] == opp_b[0]:
            continue
        p_u, p_v = wpts[u], wpts[v]
        p_oa, p_ob = wpts[opp_a[0]], wpts[opp_b[0]]
        diag = p_v - p_u
        diag_len = float(np.linalg.norm(diag))
        if diag_len <= 1e-12:
            continue
        c1 = np.cross(diag, p_oa - p_u)
        c2 = np.cross(diag, p_ob - p_u)
        if float(np.dot(c1, c2)) >= 0.0:
            continue
        candidates.append((dot_n, diag_len, fa, fb))

    # Prefer the flattest pairs and longest diagonals (true quad diagonals are longer than quad sides).
    candidates.sort(key=lambda item: (-round(item[0], 4), -item[1]))
    used = np.zeros(n_f, dtype=bool)
    quads = 0
    for _, _, fa, fb in candidates:
        if not used[fa] and not used[fb]:
            used[fa] = True
            used[fb] = True
            quads += 1
    return quads, int((~used).sum())


def _measure_glb_mesh_stats(glb_path: Path) -> dict[str, Any]:
    """Measure triangles, longest world side, and quad ratio of a static GLB without launching Blender."""
    doc = _load_glb(glb_path)
    gltf = doc.gltf
    total_tris = 0
    total_quads = 0
    total_unpaired = 0
    as_face_quad_tris = 0
    as_face_pure_tris = 0
    saw_as_face = False
    lo = np.full(3, np.inf, dtype=np.float64)
    hi = np.full(3, -np.inf, dtype=np.float64)
    explicit_ratios: list[tuple[float, int]] = []

    top_extras = gltf.get("extras") if isinstance(gltf.get("extras"), dict) else {}
    top_qr = top_extras.get("quadRatio")

    for _, node, world, _ in delivery_audit._instances(gltf):
        mesh = delivery_audit._get(gltf["meshes"], node["mesh"])
        m_extras = mesh.get("extras") if isinstance(mesh.get("extras"), dict) else {}
        pts_l: list[np.ndarray] = []
        faces_l: list[np.ndarray] = []
        off = 0
        mesh_tris = 0
        mesh_has_as_face = False
        for prim in mesh.get("primitives") or []:
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            pts, faces = delivery_audit._geometry(doc, prim, world)
            if len(faces) == 0:
                continue
            used_pts = pts[np.unique(faces)]
            lo = np.minimum(lo, used_pts.min(axis=0))
            hi = np.maximum(hi, used_pts.max(axis=0))
            total_tris += len(faces)
            mesh_tris += len(faces)
            attrs = prim.get("attributes") or {}
            if "_AS_FACE" in attrs:
                f_attr = _read_accessor(doc, attrs["_AS_FACE"], "VEC3")
                if len(f_attr) == len(pts):
                    saw_as_face = True
                    mesh_has_as_face = True
                    is_tri = f_attr[faces[:, 0], 2] >= 0.5
                    as_face_pure_tris += int(is_tri.sum())
                    as_face_quad_tris += int((~is_tri).sum())
            pts_l.append(pts.astype(np.float64))
            faces_l.append(faces.astype(np.int64) + off)
            off += len(pts)
        if isinstance(m_extras.get("quadRatio"), (int, float)) and not isinstance(m_extras.get("quadRatio"), bool):
            explicit_ratios.append((float(m_extras["quadRatio"]), max(1, mesh_tris)))
        elif faces_l and not mesh_has_as_face:
            q_cnt, t_cnt = _estimate_quad_ratio_from_tris(np.vstack(pts_l), np.vstack(faces_l))
            total_quads += q_cnt
            total_unpaired += t_cnt

    size = (hi - lo) if np.isfinite(lo).all() else np.zeros(3, dtype=np.float64)
    longest = float(size.max()) if len(size) else 0.0

    if isinstance(top_qr, (int, float)) and not isinstance(top_qr, bool):
        quad_ratio = float(top_qr)
    elif explicit_ratios:
        w_sum = sum(w for _, w in explicit_ratios)
        quad_ratio = sum(r * w for r, w in explicit_ratios) / max(1, w_sum)
    elif saw_as_face:
        quads = (as_face_quad_tris / 2.0) + float(total_quads)
        quad_ratio = quads / max(1.0, quads + float(as_face_pure_tris + total_unpaired))
    else:
        quad_ratio = total_quads / max(1, total_quads + total_unpaired)

    return {
        "triangles": int(total_tris),
        "quadRatio": round(float(max(0.0, min(1.0, quad_ratio))), 4),
        "longest": round(longest, 5),
        "size": [round(float(v), 5) for v in size],
    }


def _is_transparent_material(mat: dict[str, Any]) -> bool:
    """Return True if a glTF material uses alpha blending, alpha cutout, or transmission."""
    if not isinstance(mat, dict):
        return False
    alpha_mode = str(mat.get("alphaMode") or "OPAQUE").upper()
    if alpha_mode in ("BLEND", "MASK"):
        return True
    pbr = mat.get("pbrMetallicRoughness") or {}
    bcf = pbr.get("baseColorFactor")
    if isinstance(bcf, list) and len(bcf) >= 4 and float(bcf[3]) < 0.999:
        return True
    exts = mat.get("extensions") or {}
    if "KHR_materials_transmission" in exts:
        tr_ext = exts["KHR_materials_transmission"]
        if isinstance(tr_ext, dict) and (
            float(tr_ext.get("transmissionFactor") or 0.0) > 0.01 or "transmissionTexture" in tr_ext
        ):
            return True
    return False


def _inspect_transparent_separation(
    source_glb: Path,
    lod_paths: list[Path],
    *,
    dropped_from_lod2: set[str] | None = None,
) -> dict[str, Any]:
    """Verify transparent materials stay distinct from opaque materials across every LOD."""
    src_doc = _load_glb(source_glb)
    src_mats = src_doc.gltf.get("materials") or []
    dropped = dropped_from_lod2 or set()

    def _classify_used(doc: Any, ignore_nodes: set[str] | None = None):
        mats = doc.gltf.get("materials") or []
        trans_idx: set[int] = set()
        opaq_idx: set[int] = set()
        features: dict[str, set[str]] = {}
        skip = ignore_nodes or set()
        for _, node, _, _ in delivery_audit._instances(doc.gltf):
            if str(node.get("name") or "") in skip:
                continue
            flags = features.setdefault(str(node.get("name") or ""), set())
            mesh = delivery_audit._get(doc.gltf["meshes"], node["mesh"])
            for prim in mesh.get("primitives") or []:
                if "material" not in prim:
                    flags.add("opaque")
                    continue
                mi = int(prim["material"])
                if 0 <= mi < len(mats):
                    mat = mats[mi]
                    if _is_transparent_material(mat):
                        trans_idx.add(mi)
                        flags.add("transparent")
                    else:
                        opaq_idx.add(mi)
                        flags.add("opaque")
                    if mat.get("alphaMode") in ("MASK", "BLEND"):
                        flags.add(mat["alphaMode"])
                    for ext in ("KHR_materials_transmission", "KHR_materials_volume"):
                        if ext in (mat.get("extensions") or {}):
                            flags.add(ext)
                    if mat.get("emissiveTexture") or any(mat.get("emissiveFactor") or []):
                        flags.add("emission")
        return trans_idx, opaq_idx, features

    src_trans_all, src_opaq_all, _ = _classify_used(src_doc)
    transparent_names = [str(src_mats[i].get("name") or f"Material_{i}") for i in sorted(src_trans_all)]
    opaque_names = [str(src_mats[i].get("name") or f"Material_{i}") for i in sorted(src_opaq_all)]
    issues: list[str] = []

    for lvl, lp in enumerate(lod_paths):
        exp_trans, exp_opaq, expected = _classify_used(src_doc, dropped if lvl >= 2 else None)
        doc = _load_glb(lp)
        used_trans, used_opaq, actual = _classify_used(doc)
        for part, required in expected.items():
            missing = required - actual.get(part, set())
            if missing:
                issues.append(f"{lp.name}: {part} lost {', '.join(sorted(missing))}")
        if exp_trans and not used_trans:
            issues.append(f"{lp.name}: transparent materials merged or lost (expected {sorted(exp_trans)})")
        if exp_opaq and not used_opaq:
            issues.append(f"{lp.name}: opaque materials merged or lost (expected {sorted(exp_opaq)})")
        if len(used_trans) < len(exp_trans):
            issues.append(f"{lp.name}: transparent material count dropped ({len(used_trans)} < {len(exp_trans)})")
    return {
        "transparentMaterials": transparent_names,
        "opaqueMaterials": opaque_names,
        "separated": len(issues) == 0,
        "issues": issues,
    }


def _filter_glb_nodes(src_path: Path, dst_path: Path, drop_names: set[str]) -> list[str]:
    """Write a copy of `src_path` to `dst_path` excluding mesh nodes whose name is in `drop_names`.

    Rebuilds `nodes`, `scenes[scene].nodes`, and `meshes` cleanly so `engine_lods.build_engine_lods`
    sees only the kept meshes and preserves `_editor_compatible` when applicable.
    Returns the sorted list of actually dropped node names.
    """
    doc = _load_glb(src_path)
    out = deepcopy(doc)
    gltf = out.gltf
    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    if gltf.get("scenes"):
        scene_idx = int(gltf.get("scene", 0))
        roots = list(gltf["scenes"][scene_idx].get("nodes") or [])
    else:
        scene_idx = 0
        child_ids = {c for n in nodes for c in n.get("children") or []}
        roots = [i for i in range(len(nodes)) if i not in child_ids]
        gltf["scenes"] = [{"nodes": roots}]
        gltf["scene"] = 0

    dropped_indices: set[int] = set()
    cleared_mesh_indices: set[int] = set()
    dropped_names: list[str] = []
    for idx, node in enumerate(nodes):
        name = str(node.get("name") or "")
        if name in drop_names and "mesh" in node:
            if not node.get("children"):
                dropped_indices.add(idx)
            else:
                # Keep transform-only parent so non-thin children preserve their world pose.
                cleared_mesh_indices.add(idx)
            dropped_names.append(name)

    if not dropped_indices and not cleared_mesh_indices:
        shutil.copyfile(src_path, dst_path)
        return []

    kept_old_indices = [i for i in range(len(nodes)) if i not in dropped_indices]
    # Ensure at least one mesh node remains before writing.
    if not any("mesh" in nodes[i] and i not in cleared_mesh_indices for i in kept_old_indices):
        return []

    node_remap = {old_i: new_i for new_i, old_i in enumerate(kept_old_indices)}
    mesh_remap: dict[int, int] = {}
    new_meshes: list[dict[str, Any]] = []
    new_nodes: list[dict[str, Any]] = []
    for old_i in kept_old_indices:
        nd = deepcopy(nodes[old_i])
        if old_i in cleared_mesh_indices:
            nd.pop("mesh", None)
        if "children" in nd:
            kept_children = [node_remap[c] for c in nd["children"] if c in node_remap]
            if kept_children:
                nd["children"] = kept_children
            else:
                nd.pop("children", None)
        if "mesh" in nd:
            old_m = int(nd["mesh"])
            if old_m not in mesh_remap:
                mesh_remap[old_m] = len(new_meshes)
                new_meshes.append(deepcopy(meshes[old_m]))
            nd["mesh"] = mesh_remap[old_m]
        new_nodes.append(nd)

    gltf["nodes"] = new_nodes
    gltf["meshes"] = new_meshes
    gltf["scenes"][scene_idx]["nodes"] = [node_remap[r] for r in roots if r in node_remap]

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(_dump_glb(out))
    return sorted(dropped_names)


def _extract_collider_parts(glb_path: Path) -> list[dict[str, Any]]:
    """Extract `build_model_colliders` input dicts from every visible mesh instance in `glb_path`."""
    doc = _load_glb(glb_path)
    gltf = doc.gltf
    parts: list[dict[str, Any]] = []
    for index, node, world, _ in delivery_audit._instances(gltf):
        mesh = delivery_audit._get(gltf["meshes"], node["mesh"])
        pts_list: list[np.ndarray] = []
        faces_list: list[np.ndarray] = []
        off = 0
        for prim in mesh.get("primitives") or []:
            if prim.get("mode", 4) not in (4, 5, 6):
                continue
            pts, faces = delivery_audit._geometry(doc, prim, np.eye(4))
            if len(faces) == 0:
                continue
            pts_list.append(pts.astype(np.float64))
            faces_list.append(faces.astype(np.int64) + off)
            off += len(pts)
        if not faces_list:
            continue
        parts.append({
            "nodeIndex": int(index),
            "name": str(node.get("name") or mesh.get("name") or f"Mesh_{index}"),
            "localPoints": np.vstack(pts_list),
            "faces": np.vstack(faces_list),
            "worldMatrix": world.astype(np.float64),
        })
    return parts


def _box_colliders_per_part(parts_info: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fallback: one strictly convex 8-corner bounding box collider per mesh part."""
    boxes: list[dict[str, Any]] = []
    for part in parts_info:
        pts = np.asarray(part["localPoints"], dtype=np.float64)
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        span = hi - lo
        pad = np.where(span < 1e-4, 1e-3, 0.0)
        lo = lo - pad * 0.5
        hi = hi + pad * 0.5
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        world = np.asarray(part["worldMatrix"], dtype=np.float64)
        boxes.append({
            "nodeIndex": int(part["nodeIndex"]),
            "name": str(part["name"]),
            "type": "box",
            "points": corners.tolist(),
            "matrix": world.T.ravel().tolist(),
            "boundsMin": lo.tolist(),
            "boundsMax": hi.tolist(),
        })
    return boxes


# ---------------------------------------------------------------------------
# Blender driver helpers (thin wrappers calling existing bridges; mocked in tests)
# ---------------------------------------------------------------------------

_HIGH_TO_LOW_BAKE_SCRIPT = r"""
import json, sys, traceback
from pathlib import Path
import bpy

args = sys.argv[sys.argv.index("--") + 1:]
high_path, low_path, out_glb, resolution, meta_path, bridges_dir = (
    Path(args[0]), Path(args[1]), Path(args[2]), int(args[3]), Path(args[4]), Path(args[5])
)
sys.path.insert(0, str(bridges_dir))
import blender_refine as br


def _import_as_tagged(path: Path, tag: str) -> list:
    before = set(bpy.data.objects)
    br._import_glb(str(path))
    added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    for o in added:
        o["_as_orig_name"] = o.name
        o.name = f"{tag}_{o.name}"
    return added


def main() -> int:
    br._reset_scene()
    high_objs = _import_as_tagged(high_path, "__HIGH__")
    low_objs = _import_as_tagged(low_path, "__LOW__")
    if not high_objs or not low_objs:
        raise RuntimeError("High or low GLB contains no mesh objects")
    high_by_name = {o["_as_orig_name"]: o for o in high_objs}
    low_names = {o["_as_orig_name"] for o in low_objs}
    if (len(high_by_name) != len(high_objs) or len(low_names) != len(low_objs)
            or set(high_by_name) != low_names):
        raise RuntimeError("High and low mesh names must match one-to-one")
    parts_meta = []
    limits_file = meta_path.with_name("bake_limits.json")
    limits = json.loads(limits_file.read_text(encoding="utf-8"))
    with br._cycles_rest_pose():
        for low in low_objs:
            orig_name = low["_as_orig_name"]
            low.name = orig_name
            high = high_by_name[orig_name]
            size = min(resolution, limits.get(orig_name, resolution))
            br._smart_quad_uv(low, resolution=size)
            channels, quality = br._bake_quad_material(low, high, size)
            parts_meta.append({"name": orig_name, "resolution": size, "channels": channels, "bakeQuality": quality})
    for h in high_objs:
        me = h.data
        bpy.data.objects.remove(h, do_unlink=True)
        if me and me.users == 0:
            bpy.data.meshes.remove(me)
    required_maps = {}
    for low in low_objs:
        for slot in low.material_slots:
            if slot.material and br._find_principled_bsdf(slot.material):
                required_maps[slot.material.name] = ("occlusionTexture", "normalTexture")
    export_info = br._export_and_verify_glb(str(out_glb), len(low_objs), required_maps)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({
        "ok": True,
        "resolution": resolution,
        "parts": parts_meta,
        "export": export_info,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
"""


def _placement_texture_limits(state: Model3DState) -> dict[str, int]:
    """A per-object Cycles bake must respect each component's texture contract."""
    owners = (state.get("assembly") or {}).get("owners") or {}
    manifest = state.get("manifestPath")
    if len(owners) < 2 or not manifest or not Path(manifest).is_file():
        return {}
    components = json.loads(Path(manifest).read_text(encoding="utf-8")).get("components") or []
    caps = {c["id"]: (c.get("budget") or {}).get("textureBudgetPx") for c in components}
    return {name: caps[cid] for name, cid in owners.items()
            if type(caps.get(cid)) is int and 256 <= caps[cid] <= 4096}


def _run_blender_high_to_low_bake(
    high_path: Path,
    low_path: Path,
    out_glb: Path,
    resolution: int,
    work_dir: Path,
    *,
    cancel_event: Any = None,
    timeout: float = 360.0,
    placement_limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Bake high-poly materials/normals/AO onto low-poly mesh via `bridges/blender_refine.py`."""
    blender_exe = production.find_blender_executable()
    bridges_dir = publish_mod.bridge_scripts()
    driver = work_dir / "bake_driver.py"
    meta_path = work_dir / "bake_meta.json"
    (work_dir / "bake_limits.json").write_text(json.dumps(placement_limits or {}), encoding="utf-8")
    driver.write_text(_HIGH_TO_LOW_BAKE_SCRIPT, encoding="utf-8")
    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(driver),
        "--",
        str(high_path),
        str(low_path),
        str(out_glb),
        str(int(resolution)),
        str(meta_path),
        str(bridges_dir),
    ]
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="bake-") as scratch:
        rc, out, err, timed_out = planner.run_subprocess_bounded(
            cmd,
            cwd=work_dir,
            timeout=timeout,
            env=production.blender_env(scratch=Path(scratch)),
            cancel_event=cancel_event,
        )
    if timed_out:
        raise production.ProductionError(tr("高模到低模贴图烘焙超时"))
    if rc != 0 or not out_glb.is_file():
        diag = (err or out).decode("utf-8", errors="replace").strip()[-500:]
        raise production.ProductionError(tr("高模到低模贴图烘焙失败"), diag)
    if not meta_path.is_file():
        raise production.ProductionError(tr("烘焙没有输出逐部件质量报告"))
    report = json.loads(meta_path.read_text(encoding="utf-8"))
    if report.get("ok") is not True or not report.get("parts"):
        raise production.ProductionError(tr("烘焙质量报告无效"))
    return report


_ROUNDTRIP_PROBE_SCRIPT = r"""
import json, re, sys, traceback
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1:]
src_glb, out_json, work_dir, bridges_dir, pairs_json = (
    Path(args[0]), Path(args[1]), Path(args[2]), Path(args[3]), json.loads(args[4])
)
sys.path.insert(0, str(bridges_dir))
import blender_deliver as bd


def _inspect(objs, *, fmt=None, file_path=None):
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    pts, tris, ngons = [], 0, 0
    for o in objs:
        eo = o.evaluated_get(deps)
        for c in eo.bound_box:
            pts.append(eo.matrix_world @ Vector(c))
        me = eo.to_mesh()
        try:
            count=np.empty(len(me.polygons),dtype=np.int32)
            me.polygons.foreach_get("loop_total",count)
            tris+=int(np.maximum(0,count-2).sum())
            ngons+=int((count>4).sum())
        finally:
            eo.to_mesh_clear()
    if pts:
        mn = [min(p[i] for p in pts) for i in range(3)]
        mx = [max(p[i] for p in pts) for i in range(3)]
        size = [round(mx[i] - mn[i], 5) for i in range(3)]
    else:
        size = [0.0, 0.0, 0.0]
    mats = sorted({s.material.name for o in objs for s in o.material_slots if s.material})
    tex_refs, _ = bd._count_object_texture_channels(objs)
    if fmt == "usd" and file_path is not None:
        usd_occ = bd._inspect_usd_file_occlusion_materials(Path(file_path))
        if usd_occ:
            for o in objs:
                for s in o.material_slots:
                    m = s.material
                    if not m:
                        continue
                    ch = bd._inspect_material_texture_channels(m)
                    if "occlusion" not in ch and re.sub(r"[^A-Za-z0-9]+", "_", m.name).strip("_").lower() in usd_occ:
                        tex_refs += 1
    lod_objs = [o for o in objs if "_lod" in o.name.lower()]
    return {
        "triangles": tris,
        "ngons": ngons,
        "lodCount": len(lod_objs) if lod_objs else 1,
        "longest": round(max(size), 5) if size else 0.0,
        "size": size,
        "names": sorted(o.name for o in objs),
        "materialSlots": mats,
        "materialCount": len(mats),
        "textureRefCount": tex_refs,
        "nodeScales": [[round(float(v), 5) for v in o.scale] for o in objs],
        "mounts": {o.name: {"pivot": list(o.matrix_world.translation),
                            "parent": o.parent.name if o.parent and o.parent.type=="MESH" else None,
                            "uvLayers":len(o.data.uv_layers),"vertexColors":bool(o.data.color_attributes)}
                   for o in objs},
    }


def main() -> int:
    work_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src_glb))
    bpy.context.view_layer.update()
    src_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    # Preserve mesh origins and parent relationships. Geometry local to
    # a hinge must not be translated to the scene origin for inspection.
    for o in src_objs:
        if o.data and o.data.users == 1:
            o.data.name = o.name
    expected = _inspect(src_objs)
    # Geometry and texture adaptation depend on the format. Keep independent
    # axis conversion, embedded files, receipts and factory-clean reimports for
    # every engine, but build the material graph just once per format.
    formats = list(dict.fromkeys(fmt for _, fmt in pairs_json))
    if len(formats) > 1:
        base_blend = work_dir / "base.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(base_blend))
    exports = {}
    for i, fmt in enumerate(formats):
        if i:
            bpy.ops.wm.open_mainfile(filepath=str(base_blend))
        objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        prep = bd._prepare_materials_for_export(objs, fmt, work_dir / f"_unpacked_{fmt}")
        for eng, kind in pairs_json:
            if kind != fmt:
                continue
            exp_dir = work_dir / f"{eng}_{fmt}"
            exp_dir.mkdir(parents=True, exist_ok=True)
            ext = "usdc" if fmt == "usd" else fmt
            out_file = exp_dir / f"lod0.{ext}"
            receipt = {}
            bpy.ops.object.select_all(action="DESELECT")
            for o in objs:
                o.select_set(True)
            bpy.context.view_layer.objects.active = objs[0]
            if fmt == "glb":
                bpy.ops.export_scene.gltf(
                    filepath=str(out_file), export_format="GLB", use_selection=True,
                    export_yup=True, export_apply=True, export_normals=True,
                    export_tangents=True, export_materials="EXPORT",
                )
            elif fmt == "fbx":
                ax_fwd, ax_up = ("X", "Z") if eng == "unreal" else (("-Z", "Y") if eng == "unity" else ("-Y", "Z"))
                bd.export_portable_fbx(
                    filepath=str(out_file), use_selection=True, use_custom_props=True,
                    axis_forward=ax_fwd, axis_up=ax_up, global_scale=1.0,
                    apply_scale_options="FBX_SCALE_NONE", mesh_smooth_type="FACE",
                    use_tspace=True, bake_anim=False,
                )
                import hashlib
                checksum = hashlib.sha256()
                with out_file.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        checksum.update(chunk)
                receipt["exportSha256"] = checksum.hexdigest()
            elif fmt == "usd":
                bpy.ops.wm.usd_export(
                    filepath=str(out_file), selected_objects_only=True,
                    export_materials=True, export_uvmaps=True, export_normals=True,
                )
                bd._patch_usd_occlusion_maps(out_file, prep["usdOcclusionBindings"])
            else:
                raise ValueError(f"Unknown round-trip format: {fmt}")
            exports[eng, fmt] = (out_file, receipt, prep)
    rows = []
    for eng, fmt in pairs_json:
        out_file, receipt, prep = exports[eng, fmt]
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if fmt == "glb":
            bpy.ops.import_scene.gltf(filepath=str(out_file))
        elif fmt == "fbx":
            bpy.ops.import_scene.fbx(filepath=str(out_file))
        elif fmt == "usd":
            bpy.ops.wm.usd_import(filepath=str(out_file))
        bpy.context.view_layer.update()
        re_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        reimp = _inspect(re_objs, fmt=fmt, file_path=out_file)
        reimp["explainedUnsupportedTextureRefs"] = prep["explainedUnsupportedCount"]
        reimp["explainedUnsupportedMaps"] = prep["explainedUnsupportedMaps"]
        reimp["notices"] = prep["notices"]
        rows.append({"engine": eng, "format": fmt, "expected": expected, "reimported": reimp, **receipt})
    out_json.write_text(json.dumps({"ok": True, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
"""


def _run_export_roundtrip_probe(
    glb_path: Path,
    work_dir: Path,
    engines: list[str],
    *,
    cancel_event: Any = None,
    timeout: float = 240.0,
) -> list[dict[str, Any]]:
    """Export `glb_path` in Blender and re-import it to collect inputs for `stage_quality.check_export_roundtrip`."""
    blender_exe = production.find_blender_executable()
    bridges_dir = publish_mod.bridge_scripts()
    pairs: list[list[str]] = []
    for eng in engines or ["generic"]:
        e = str(eng).strip().lower()
        fmt = "fbx" if e in ("unity", "unreal") else "glb"
        if e not in _VALID_PACK_ENGINES:
            raise production.ProductionError(tr("不支持的引擎名称"))
        if [e, fmt] not in pairs:
            pairs.append([e, fmt])
    work_dir.mkdir(parents=True, exist_ok=True)
    driver = work_dir / "roundtrip_probe.py"
    driver.write_text(_ROUNDTRIP_PROBE_SCRIPT, encoding="utf-8")
    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(driver),
        "--",
        str(glb_path),
    ]
    # Blend snapshots, unpacked maps and GLB reimports are probe-local. Only
    # the receipt and the exact FBX files used by fbx_artifact survive it.
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="rt-") as tmp:
        scratch = Path(tmp).resolve()
        out_json = scratch / "roundtrip_probe.json"
        cmd.extend([str(out_json), str(scratch), str(bridges_dir), json.dumps(pairs)])
        rc, out, err, timed_out = planner.run_subprocess_bounded(
            cmd,
            cwd=work_dir,
            timeout=timeout,
            env=production.blender_env(scratch=scratch),
            cancel_event=cancel_event,
        )
        if timed_out:
            raise production.ProductionError(tr("导出往返核验超时"))
        if rc != 0 or not out_json.is_file():
            diag = (err or out).decode("utf-8", errors="replace").strip()[-500:]
            raise production.ProductionError(tr("导出往返核验失败"), diag)
        data = json.loads(out_json.read_text(encoding="utf-8"))
        rows = list(data.get("rows") or [])
        if data.get("ok") is not True or sorted([[r["engine"], r["format"]] for r in rows]) != sorted(pairs):
            raise production.ProductionError(tr("导出往返回执未覆盖全部目标引擎和格式"))
        for engine, fmt in pairs:
            if fmt == "fbx":
                relative = Path(engine + "_fbx") / "lod0.fbx"
                target = work_dir / "probe_work" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                (scratch / relative).replace(target)
        out_json.replace(work_dir / out_json.name)
    return rows


# ---------------------------------------------------------------------------
# Texture extraction & engine material notes for `pack`
# ---------------------------------------------------------------------------

def _decode_glb_image_to_png(doc: Any, image_index: int, dst: Path) -> str | None:
    gltf = doc.gltf
    images = gltf.get("images") or []
    if not (0 <= image_index < len(images)):
        return None
    img = images[image_index]
    raw: bytes | None = None
    if "bufferView" in img:
        bv = delivery_audit._get(gltf["bufferViews"], int(img["bufferView"]))
        buf = _get_buffer_bytes(doc, bv["buffer"])
        off = int(bv.get("byteOffset", 0))
        raw = bytes(memoryview(buf)[off : off + int(bv["byteLength"])])
    elif isinstance(img.get("uri"), str) and "," in img["uri"]:
        raw = base64.b64decode(img["uri"].split(",", 1)[1])
    if not raw:
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(raw)) as im:
        # Keep embedded, lossless PNG data in its original bit depth.
        if im.format=="PNG" and raw.endswith(b"IEND\xaeB`\x82"):
            im.verify()
            dst.write_bytes(raw)
        else:
            im.save(dst,format="PNG",compress_level=2)
    return str(dst)


def _tex_image_index(gltf: dict[str, Any], slot: dict[str, Any] | None) -> int | None:
    if not isinstance(slot, dict) or "index" not in slot:
        return None
    textures = gltf.get("textures") or []
    ti = int(slot["index"])
    if not (0 <= ti < len(textures)):
        return None
    tex = textures[ti]
    src = tex.get("source")
    if src is None:
        ext = tex.get("extensions") or {}
        for k in ("EXT_texture_webp", "EXT_texture_avif"):
            if k in ext and "source" in ext[k]:
                src = ext[k]["source"]
                break
    return int(src) if src is not None else None


def _extract_glb_textures_for_pack(glb_path: Path, raw_dir: Path) -> tuple[dict[str, Any], dict[str, bool]]:
    """Extract embedded texture sets and material feature flags from a GLB for `deliver.pack_engine_textures`."""
    doc = _load_glb(glb_path)
    gltf = doc.gltf
    materials = gltf.get("materials") or []
    features = {
        "hasTransmission": False,
        "hasVolume": False,
        "hasAlphaBlend": False,
        "hasAlphaMask": False,
        "hasDoubleSided": False,
        "hasClearcoat": False,
        "hasSheen": False,
        "hasSubsurface": False,
        "hasIor": False,
        "hasEmission": False,
        "hasNormal": False,
    }
    sets: list[dict[str, Any]] = []
    # A shared albedo does not imply shared normals, ORM, UV transforms or factors.
    group_index: dict[str, int] = {}
    images: dict[int,str | None]={}

    def extract(index):
        if index not in images:
            images[index]=_decode_glb_image_to_png(doc,index,raw_dir / f"image_{index}.png")
        return images[index]

    for mi, mat in enumerate(materials):
        if not isinstance(mat, dict):
            continue
        pbr = mat.get("pbrMetallicRoughness") or {}
        exts = mat.get("extensions") or {}
        alpha_mode = str(mat.get("alphaMode") or "OPAQUE").upper()
        alpha_cutoff = float(mat.get("alphaCutoff", 0.5)) if alpha_mode == "MASK" else None
        double_sided = bool(mat.get("doubleSided", False))
        tr_ext = exts.get("KHR_materials_transmission")
        vol_ext = exts.get("KHR_materials_volume")
        ior_ext = exts.get("KHR_materials_ior")
        cc_ext = exts.get("KHR_materials_clearcoat")
        sheen_ext = exts.get("KHR_materials_sheen")
        sss_ext = (
            exts.get("KHR_materials_subsurface")
            or exts.get("EXT_materials_subsurface")
            or ((mat.get("extras") or {}).get("subsurface") if isinstance(mat.get("extras"), dict) else None)
        )
        is_trans = _is_transparent_material(mat)
        has_tr = isinstance(tr_ext, dict) and (
            float(tr_ext.get("transmissionFactor") or 0.0) > 0.01 or "transmissionTexture" in tr_ext
        )
        if alpha_mode == "MASK":
            features["hasAlphaMask"] = True
        elif has_tr:
            features["hasTransmission"] = True
        elif is_trans:
            features["hasAlphaBlend"] = True
        if has_tr:
            features["hasTransmission"] = True
        if isinstance(vol_ext, dict):
            features["hasVolume"] = True
        if double_sided:
            features["hasDoubleSided"] = True
        ior_val = float(ior_ext["ior"]) if isinstance(ior_ext, dict) and "ior" in ior_ext else None
        if ior_val is not None:
            features["hasIor"] = True
        if isinstance(cc_ext, dict) and (float(cc_ext.get("clearcoatFactor") or 0.0) > 0.0 or "clearcoatTexture" in cc_ext):
            features["hasClearcoat"] = True
        if isinstance(sheen_ext, dict) and (
            any(float(c) > 1e-4 for c in (sheen_ext.get("sheenColorFactor") or []))
            or "sheenColorTexture" in sheen_ext
        ):
            features["hasSheen"] = True
        if isinstance(sss_ext, dict) and sss_ext:
            features["hasSubsurface"] = True
        if mat.get("normalTexture"):
            features["hasNormal"] = True
        em_fac = mat.get("emissiveFactor") or [0.0, 0.0, 0.0]
        if mat.get("emissiveTexture") or any(float(c) > 1e-4 for c in em_fac):
            features["hasEmission"] = True

        base_img = _tex_image_index(gltf, pbr.get("baseColorTexture"))
        gkey = json.dumps({key: value for key, value in mat.items() if key != "name"}, sort_keys=True)
        if gkey not in group_index:
            s_idx = len(sets)
            group_index[gkey] = s_idx
            bcf = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
            sets.append({
                "index": s_idx,
                "name": str(mat.get("name") or f"set{s_idx}"),
                "materials": [],
                "transparent": is_trans,
                "alphaMode": alpha_mode,
                **({"alphaCutoff": alpha_cutoff} if alpha_cutoff is not None else {}),
                "doubleSided": double_sided,
                "features": {
                    "alphaMode": alpha_mode,
                    "alphaCutoff": alpha_cutoff,
                    "doubleSided": double_sided,
                    "transmission": float(tr_ext.get("transmissionFactor") or 0.0) if isinstance(tr_ext, dict) else None,
                    "ior": ior_val,
                    "clearcoat": {
                        "factor": float(cc_ext.get("clearcoatFactor") or 0.0),
                        "roughness": float(cc_ext.get("clearcoatRoughnessFactor") or 0.0),
                    } if isinstance(cc_ext, dict) else None,
                    "sheen": dict(sheen_ext) if isinstance(sheen_ext, dict) else None,
                    "subsurface": dict(sss_ext) if isinstance(sss_ext, dict) else None,
                },
                "files": {},
                "channels": {},
                "scalars": {
                    "albedo": [float(c) for c in bcf[:3]],
                    "alpha": float(bcf[3]),
                    "roughness": float(pbr.get("roughnessFactor", 1.0)),
                    "metallic": float(pbr.get("metallicFactor", 1.0)),
                },
            })
        grp = sets[group_index[gkey]]
        mname = str(mat.get("name") or f"Mat_{mi}")
        if mname not in grp["materials"]:
            grp["materials"].append(mname)

        if "albedo" not in grp["files"] and base_img is not None:
            saved = extract(base_img)
            if saved:
                grp["files"]["albedo"] = saved
        nrm_img = _tex_image_index(gltf, mat.get("normalTexture"))
        if "normal" not in grp["files"] and nrm_img is not None:
            saved = extract(nrm_img)
            if saved:
                grp["files"]["normal"] = saved
        mr_img = _tex_image_index(gltf, pbr.get("metallicRoughnessTexture"))
        if mr_img is not None and ("roughness" not in grp["files"] or "metallic" not in grp["files"]):
            saved = extract(mr_img)
            if saved:
                grp["files"].setdefault("roughness", saved)
                grp["channels"].setdefault("roughness", 1)
                grp["files"].setdefault("metallic", saved)
                grp["channels"].setdefault("metallic", 2)
        ao_img = _tex_image_index(gltf, mat.get("occlusionTexture"))
        if "ao" not in grp["files"] and ao_img is not None:
            saved = extract(ao_img)
            if saved:
                grp["files"]["ao"] = saved
                grp["channels"]["ao"] = 0
        em_img = _tex_image_index(gltf, mat.get("emissiveTexture"))
        if "emission" not in grp["files"] and em_img is not None:
            saved = extract(em_img)
            if saved:
                grp["files"]["emission"] = saved
        tr_ext = exts.get("KHR_materials_transmission") or {}
        tr_img = _tex_image_index(gltf, tr_ext.get("transmissionTexture")) if isinstance(tr_ext, dict) else None
        if "transmission" not in grp["files"] and tr_img is not None:
            saved = extract(tr_img)
            if saved:
                grp["files"]["transmission"] = saved
                grp["channels"]["transmission"] = 0
        vol_ext = exts.get("KHR_materials_volume") or {}
        tk_img = _tex_image_index(gltf, vol_ext.get("thicknessTexture")) if isinstance(vol_ext, dict) else None
        if "thickness" not in grp["files"] and tk_img is not None:
            saved = extract(tk_img)
            if saved:
                grp["files"]["thickness"] = saved
                grp["channels"]["thickness"] = 1

    if not sets:
        raw_info: dict[str, Any] = {
            "files": {},
            "channels": {},
            "scalars": {"albedo": [1.0, 1.0, 1.0], "roughness": 0.5, "metallic": 0.0},
            "sets": [],
            "textureSets": 1,
        }
    else:
        raw_info = {
            "files": sets[0]["files"],
            "channels": sets[0]["channels"],
            "scalars": sets[0]["scalars"],
            "sets": sets,
            "textureSets": len(sets),
        }
    if len(sets) > 1:
        # Preserve the most detailed channel of each set up to the engine
        # limit. Do not inflate every small surface to a full-scene atlas.
        sides={}
        for entry in sets:
            for path in set(entry["files"].values()):
                if path not in sides:
                    with Image.open(path) as image:
                        edge=max(image.size)
                    sides[path]=max(4,1 << (edge-1).bit_length())
            entry["sourceSides"]={slot:sides[path] for slot,path in entry["files"].items()}
            entry["sourceResolution"]=max(entry["sourceSides"].values(),default=4)
    return raw_info, features


def _material_note_for_engine(engine: str, features: dict[str, bool]) -> str:
    """Short user-facing Chinese material compatibility note per engine."""
    has_trans = bool(features.get("hasTransmission") or features.get("hasVolume"))
    has_blend = bool(features.get("hasAlphaBlend"))
    has_mask = bool(features.get("hasAlphaMask"))
    has_double = bool(features.get("hasDoubleSided"))
    has_coat = bool(features.get("hasClearcoat"))
    has_sheen = bool(features.get("hasSheen"))
    has_sss = bool(features.get("hasSubsurface"))
    has_emissive = bool(features.get("hasEmission"))

    if engine == "unity":
        if has_trans:
            base = tr(
                "Unity（URP/HDRP）：使用 OpenGL (+Y) 法线与 MetallicSmoothness（RGBA）贴图；"
                "URP 标准材质不支持透射（KHR_materials_transmission），半透明冰/玻璃材质在 URP 中需改为透明混合（Alpha Blend）或自定义 Shader Graph。"
            )
        elif has_blend:
            base = tr(
                "Unity（URP/HDRP）：使用 OpenGL (+Y) 法线与 MetallicSmoothness（RGBA）贴图；"
                "半透明部件保持独立透明材质槽，请勿与不透明材质合并。"
            )
        else:
            base = tr(
                "Unity（URP/HDRP）：使用 OpenGL (+Y) 法线、MetallicSmoothness（RGB=金属度，A=光滑度）与独立 AO 贴图，导入时请保留原始切线。"
            )
        if has_mask:
            base += tr(" 含镂空裁片材质（Alpha Clipping / Cutout），请在材质开启 Alpha Clip 并按 alphaCutoff 设置裁切阈值。")
        if has_double:
            base += tr(" 含双面渲染材质，请在材质设置 Render Face = Both（Cull Off）。")
    elif engine == "unreal":
        if has_trans:
            base = tr(
                "Unreal Engine 5：使用 DirectX (-Y) 法线与 ORM（R=AO、G=粗糙度、B=金属度）贴图；"
                "FBX 不自动绑定透射与厚度通道，半透明材质请改用 Interchange 导入 GLB 或在 Translucent/Substrate 材质中连接透射贴图。"
            )
        else:
            base = tr(
                "Unreal Engine 5：使用 DirectX (-Y) 法线与 ORM（R=AO、G=粗糙度、B=金属度）贴图，导入时请保留法线与 MikkTSpace 切线。"
            )
        if has_mask:
            base += tr(" 含镂空裁片材质，请使用 Masked 混合模式（OpacityMaskClipValue 对应 alphaCutoff）。")
        if has_double:
            base += tr(" 含双面渲染材质，请勾选 Two Sided。")
    elif engine == "godot":
        if has_trans:
            base = tr(
                "Godot 4：直接读取 GLB 与 ORM 贴图（OpenGL +Y 法线）；StandardMaterial3D 支持折射/透明，"
                "但不原生计算体积吸收（KHR_materials_volume），如需深度体积衰减请用自定义 Spatial ShaderMaterial。"
            )
        else:
            base = tr("Godot 4：直接读取 GLB 与 ORM 贴图（OpenGL +Y 法线），导入时保留原始切线即可。")
        if has_mask:
            base += tr(" 含镂空裁片材质，已映射为 ALPHA_SCISSOR（alpha_scissor_threshold）。")
        if has_double:
            base += tr(" 含双面渲染材质，已映射为 cull_disabled。")
    elif engine == "blender":
        base = tr("Blender 4/5：使用 OpenGL (+Y) 法线与 Principled BSDF 贴图，完整保留透射、体积吸收与自发光通道。")
    else:
        if has_trans:
            base = tr("通用 glTF 2.0：使用 OpenGL (+Y) 法线与标准 PBR 贴图，保留 KHR_materials_transmission 与 KHR_materials_volume 扩展。")
        else:
            base = tr("通用 glTF 2.0：使用 OpenGL (+Y) 法线与独立 PBR 贴图（albedo/normal/roughness/metallic/ao）。")
        if has_mask:
            base += tr(" 含 alphaMode=MASK 镂空裁片与 alphaCutoff 参数。")
        if has_double:
            base += tr(" 含 doubleSided 双面渲染标记。")

    advanced = [
        label
        for flag, label in (
            (has_coat, "Clearcoat"),
            (has_sheen, "Sheen"),
            (has_sss, "Subsurface"),
        )
        if flag
    ]
    if advanced:
        base += tr(" 含高级 PBR 特性（{features}），已写入 materialMapping 供引擎材质脚本对齐。", features="/".join(advanced))
    if has_emissive:
        return base + tr(" 自发光已输出独立贴图，辉光效果由引擎后处理控制。")
    return base


# ---------------------------------------------------------------------------
# QA fault translation & doubt construction (pure functions)
# ---------------------------------------------------------------------------

def _check_label_zh(check: str) -> str:
    if check == "scale_pivots":
        return tr("尺度与轴心")
    if check == "topology":
        return tr("拓扑")
    if check == "uv":
        return tr("UV 展平")
    if check == "textures":
        return tr("贴图与材质")
    if check == "lod":
        return tr("多级 LOD")
    if check == "collision":
        return tr("碰撞体")
    if check == "joints":
        return tr("活动关节")
    if check == "export_roundtrip":
        return tr("导出往返")
    if check == "light_check":
        return tr("灯光渲染")
    if check == "rig_handoff":
        return tr("角色骨架")
    return tr("交付体检")


def _tool_for_check(check: str) -> str:
    if check in ("uv", "textures", "light_check"):
        return "texture"
    if check == "joints":
        return "joint"
    if check in ("scale_pivots", "collision"):
        return "part"
    return "shape"


def _fault_doubts(qa_block: dict[str, Any], *, tried: int) -> list[Doubt]:
    """Build one plain-Chinese Doubt per remaining fault and per not-run check."""
    doubts: list[Doubt] = []
    for fault in qa_block.get("faults") or []:
        if not isinstance(fault, dict):
            continue
        chk = str(fault.get("check") or "qa")
        part = str(fault.get("part") or "").strip()
        what = str(fault.get("what") or "").strip()
        label = _check_label_zh(chk)
        if part:
            text = tr("部件“{part}”在{label}检查中未通过：{what}", part=part, label=label, what=what)
        else:
            text = tr("模型在{label}检查中未通过：{what}", label=label, what=what)
        entry: Doubt = {
            "what": text,
            "tried": int(tried),
            "tool": _tool_for_check(chk),
            "nodeId": "qa",
        }
        if part:
            entry["componentId"] = part
        doubts.append(entry)
    for item in qa_block.get("notRun") or []:
        if not isinstance(item, dict):
            continue
        chk = str(item.get("check") or "qa")
        reason = str(item.get("reason") or "").strip()
        label = _check_label_zh(chk)
        doubts.append({
            "what": tr("交付体检项“{label}”未能运行（{reason}），不能算作通过，请人工复核", label=label, reason=reason),
            "tried": int(tried),
            "tool": _tool_for_check(chk),
            "nodeId": "qa",
        })
    if not doubts and not qa_block.get("passed"):
        doubts.append({
            "what": tr("交付体检未通过，请检查交付报告并人工复核"),
            "tried": int(tried),
            "tool": "shape",
            "nodeId": "qa",
        })
    return doubts


# ---------------------------------------------------------------------------
# Node 1: arc — archive highpoly master as asset v1
# ---------------------------------------------------------------------------

def _resolve_arc_source(state: Model3DState, store: Any, out_dir: Path) -> tuple[Path, str | None, str | None]:
    """Locate the assembled highpoly GLB (or imported sourceAssetId) and return (path, parent_asset_id)."""
    if state.get("deriveFromMaster"):
        from ... import model_masters
        info=model_masters.lookup(store,state["sourceAssetId"],verify=True)
        if not info:
            raise Problem(404,tr("没有找到可用的高模母版"))
        return Path(info["previewPath"]),info["masterId"],info.get("version")
    best = state.get("bestAssembly") or {}
    asm = state.get("assembly") or {}
    for candidate in (best.get("glbPath"), asm.get("glbPath")):
        if candidate and Path(str(candidate)).is_file():
            parent = asm.get("assetId") or state.get("sourceAssetId")
            return Path(str(candidate)), (str(parent) if parent else None),None

    asset_id = best.get("assetId") or asm.get("assetId") or state.get("sourceAssetId")
    if asset_id and store is not None:
        staged = out_dir / "source_input.glb"
        with store.open_asset_path(str(asset_id)) as p:
            shutil.copyfile(p, staged)
        return staged, str(asset_id),None

    raise Problem(422, tr("缺少可供归档的高模 GLB 文件"))


def arc(state: Model3DState) -> dict[str, Any]:
    """Store the assembled highpoly master as v1 asset in the library (idempotent via ctx.once)."""
    ctx = gates.context()
    ctx.check_cancelled()
    out_dir = ctx.new_dir()
    store = ctx.store

    src_path, parent_candidate, version = _resolve_arc_source(state, store, out_dir)
    sha = file_digest(src_path)
    master_copy = out_dir / "master_v1.glb"
    if src_path.resolve() != master_copy.resolve():
        shutil.copyfile(src_path, master_copy)

    base_name = str(state.get("name") or "model").strip().removesuffix(".glb") or "model"
    asset_name = f"{base_name}_v1.glb"

    # Only pass parent_id when a distinct parent revision actually exists in store.
    parent_id: str | None = None
    if parent_candidate and parent_candidate != f"glb-{sha}":
        try:
            store.asset(parent_candidate)
            parent_id = parent_candidate
        except Problem:
            parent_id = None

    def _do_import() -> dict[str, Any]:
        from ...store import MAX_GLB_BYTES
        from .plan import asset_type_of
        # A hand-edited assembly is no longer analytic, but it is still our own local build.
        assembly = state.get("assembly") or {}
        internal = bool(version or assembly.get("procedural") or assembly.get("local"))
        asset_type = asset_type_of(state)
        rec = store.import_path(
            master_copy,
            source="local",
            parent_id=parent_id,
            operation={
                "kind": "highpoly_master",
                "version": 1,
                "assetType": asset_type,
                "runId": ctx.run_id,
                "sha256": sha,
            },
            name=asset_name,
            category=_store_category(state),
            tags=["master", "v1", *(["character"] if asset_type == "organic_character" else [])],
            **({"_authoring":True} if internal and master_copy.stat().st_size > MAX_GLB_BYTES else {}),
        )
        return {
            "assetId": rec["id"],
            "sha256": rec["sha256"],
            "revisionId": rec.get("revisionId"),
            "version": 1,
        }

    once_key = f"arc:{sha}"
    try:
        archived = ctx.once(once_key, _do_import)
    except gates.Unsure:
        # Crash happened after `once_begin` and before `once_done`: look up the content-addressed asset first.
        expected_id = f"glb-{sha}"
        try:
            existing = store.asset(expected_id)
            archived = {
                "assetId": existing["id"],
                "sha256": existing["sha256"],
                "version": 1,
            }
        except Problem:
            archived = _do_import()
        records = getattr(ctx, "records", None)
        if records is not None:
            records.once_done(ctx.run_id, once_key, archived)

    master = {
        "assetId": archived["assetId"],
        "path": str(master_copy),
        "sha256": sha,
        "version": 1,
    }
    if archived["sha256"] != sha:
        raise master_source._failure()
    master_source.check_master(master)
    if not store.is_protected(master["assetId"]) and not (parent_candidate and store.is_protected(parent_candidate)):
        master.update(master_source.archive(state,store,master_copy,sha,ctx.check_cancelled,
                                             getattr(ctx,"cancel",None),version=version))
    master_source.check_master(master)
    ctx.log(f"arc: archived v1 master {master['assetId']} ({sha[:12]})")
    return {
        "master": master,
        "history": [{"node": "arc", "assetId": master["assetId"], "sha256": sha, "version": 1}],
    }


def review_arc(state: Model3DState) -> InterruptRequest:
    m = state.get("master") or {}
    return {
        "kind": "form_confirm",
        "title": tr("已归档高模母版 v1"),
        "summary": tr("高模已存入资产库（ID：{asset_id}），确认后继续交付流程。", asset_id=m.get("assetId") or "-"),
        "items": [],
        "assetId": m.get("assetId"),
        "options": [
            {"action": "approve", "label": tr("继续"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"master": m},
    }


# ---------------------------------------------------------------------------
# Node 2: repair — safe geometry repair, skipped when clean
# ---------------------------------------------------------------------------

@master_source.preserved
def repair(state: Model3DState) -> dict[str, Any]:
    """Repair blocking geometry defects without changing pivots or node names; skip when clean."""
    ctx = gates.context()
    ctx.check_cancelled()
    master_path = _latest_model_path(state, prefer=("master",))
    if master_path is None:
        raise Problem(422, tr("缺少高模母版文件，无法执行几何修复"))

    master = state.get("master") or {}
    # Audit read-only first; only copy master_path to high_source.glb if repair will actually run.
    archived = master_source.load_recipe(master, master_path) if master.get("recipePath") else None
    audit = delivery_audit.audit_master_geometry if archived else delivery_audit.audit_delivery
    original_report = audit(master_path)
    if not game_asset._has_blocking_geometry_defect(original_report):
        ctx.log("repair: no blocking geometry defect, skipped")
        return {
            "repaired": {
                "repaired": False,
                "skipped": True,
                "path": str(master_path),
                "repairs": [],
                "notices": [],
            },
            "history": [{"node": "repair", "repaired": False, "skipped": True}],
        }

    # No geometry processor receives the archive as an in-place work file.
    out_dir = ctx.new_dir()
    source_copy = out_dir / "high_source.glb"
    shutil.copyfile(master_path, source_copy)
    repaired_glb = out_dir / "repaired.glb"
    res = geometry_repair.repair_glb_geometry(source_copy, repaired_glb)
    if not res.get("repaired"):
        ctx.log("repair: geometry_repair made no safe changes, keeping master")
        return {
            "repaired": {
                "repaired": False,
                "skipped": False,
                "path": str(source_copy),
                "repairs": list(res.get("repairs") or []),
                "notices": list(res.get("notices") or []),
            },
            "history": [{"node": "repair", "repaired": False, "skipped": False}],
        }

    candidate_path = Path(str(res["path"]))
    try:
        repaired_report = audit(candidate_path)
        pivots_ok = game_asset._pivots_match(original_report["nodes"], repaired_report["nodes"])
        improved = not game_asset._has_blocking_geometry_defect(repaired_report)
    except (Problem, ValueError) as exc:
        logger.warning("repair post-audit failed on %s: %s", candidate_path, exc)
        pivots_ok = False

    if not pivots_ok or not improved:
        reason = (tr("自动修复改变了部件名称或轴心，已回退保留原高模") if not pivots_ok
                  else tr("自动修复后仍有阻断性几何缺陷，已保留原高模"))
        ctx.doubt({
            "what": reason,
            "nodeId": "repair",
            "tool": "shape",
        })
        return {
            "repaired": {
                "repaired": False,
                "reverted": True,
                "path": str(source_copy),
                "repairs": [],
                "notices": [reason],
            },
            "history": [{"node": "repair", "repaired": False, "reverted": True}],
        }

    ctx.log(f"repair: applied {len(res.get('repairs') or [])} safe geometry repair(s)")
    return {
        "repaired": {
            "repaired": True,
            "skipped": False,
            "path": str(candidate_path),
            "repairs": list(res.get("repairs") or []),
            "notices": list(res.get("notices") or []),
        },
        "history": [{"node": "repair", "repaired": True, "count": len(res.get("repairs") or [])}],
    }


def review_repair(state: Model3DState) -> InterruptRequest:
    rep = state.get("repaired") or {}
    summary = (
        tr("几何检查无阻断缺陷，已跳过修复。")
        if rep.get("skipped")
        else tr("已执行 {n} 项几何修复。", n=len(rep.get("repairs") or []))
        if rep.get("repaired")
        else tr("未应用几何修改，继续使用原高模。")
    )
    return {
        "kind": "form_confirm",
        "title": tr("几何修复结果"),
        "summary": summary,
        "items": [],
        "assetId": (state.get("master") or {}).get("assetId"),
        "options": [
            {"action": "approve", "label": tr("继续"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"repaired": rep},
    }


# ---------------------------------------------------------------------------
# Node 3: retopo — quad retopology only when over budget, low quad ratio, or QA rework
# ---------------------------------------------------------------------------

def _mesh_pivots(path: Path) -> dict[str, np.ndarray]:
    pivots = {}
    for _, node, world, _ in delivery_audit._instances(_load_glb(path).gltf):
        name = node.get("name")
        if not name or name in pivots:
            raise ValueError(tr("网格名称缺失或重复，无法一一匹配高低模"))
        pivots[name] = world[:3, 3]
    if not pivots:
        raise ValueError(tr("模型中没有可见网格"))
    return pivots


def _verify_mesh_pair(reference: dict[str, np.ndarray], path: Path) -> None:
    candidate = _mesh_pivots(path)
    if reference.keys() != candidate.keys():
        raise ValueError(tr("高低模部件不一致：{parts}", parts=", ".join(sorted(reference.keys() ^ candidate.keys()))))
    for name, pivot in reference.items():
        if not np.allclose(candidate[name], pivot, atol=1e-5, rtol=0):
            raise ValueError(tr("低模部件 {name} 轴心改变", name=name))


def _silhouettes(path: Path, anchors=None):
    doc = _load_glb(path)
    triangles = []
    for _, node, world, _ in delivery_audit._instances(doc.gltf):
        for prim in doc.gltf["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) in (4, 5, 6):
                vertices, faces = delivery_audit._geometry(doc, prim, world)
                triangles.append(vertices[faces])
    return stage_quality._rasterize_silhouette_views(np.concatenate(triangles), 256, anchors)


def _plan_retopo_params(
    src_stats: dict[str, Any],
    budget: dict[str, Any],
    qa_round: int,
    qa_faults: list[dict[str, Any]],
) -> tuple[int, bool, bool, list[str]]:
    """Compute (target_quads, preserve_sharp, optimize_topology, adjustments) using budget and QA faults."""
    src_tris = int(src_stats["triangles"])
    max_tris = int(budget["maxTriangles"])
    bump = float(budget.get("retopoBudgetBumpFactor", 1.25))
    min_faces = min(deliver._QUAD_RETOPO_MIN_FACES, max(12, max_tris // 2))

    target_tris = min(src_tris, max_tris) if src_tris > max_tris else max(min_faces * 2, src_tris)
    preserve_sharp = True
    optimize_topology = True
    adjustments: list[str] = []

    if qa_round > 0 and qa_faults:
        retopo_faults = [f for f in qa_faults if f.get("fix") == "retopo"]
        checks = {str(f.get("check") or "") for f in retopo_faults}
        whats = " ".join(str(f.get("what") or "").lower() for f in retopo_faults)

        budget_fault = "triangle_budget" in whats
        if budget_fault:
            tighten = 0.85 ** qa_round
            target_tris = max(24, int(round(max_tris * tighten)))
            adjustments.append(f"tighten_budget(round={qa_round},target_tris={target_tris})")

        if "topology" in checks and any(
            tok in whats for tok in ("non_manifold", "non-manifold", "degenerate", "duplicate", "interior", "inward", "boundary", "ngon")
        ):
            if not budget_fault:
                target_tris = min(max_tris, int(round(target_tris * (bump ** min(qa_round, 2)))))
            if qa_round >= 2:
                preserve_sharp = False
                adjustments.append("relax_preserve_sharp")
            adjustments.append(f"heal_topology(target_tris={target_tris})")

        if "lod" in checks:
            if not budget_fault:
                scale = 0.9 if qa_round == 1 else 0.8
                target_tris = min(max_tris, max(24, int(round(min(src_tris, max_tris) * scale))))
                if qa_round >= 2:
                    preserve_sharp = False
            adjustments.append(f"clean_flow_for_{'_'.join(sorted(checks))}")

    target_quads = min(150000, max(deliver._QUAD_RETOPO_MIN_FACES, int(round(target_tris / 2.0))))
    return target_quads, preserve_sharp, optimize_topology, adjustments


@master_source.preserved
def retopo(state: Model3DState) -> dict[str, Any]:
    """Run Quadriflow retopology only when over budget, quad ratio is too low, or QA requested rework."""
    ctx = gates.context()
    ctx.check_cancelled()
    src_path = _latest_model_path(state, prefer=("repaired", "master"))
    if src_path is None:
        raise Problem(422, tr("缺少待重拓扑的模型文件"))

    budget = _effective_budget(state)
    stats = _measure_glb_mesh_stats(src_path)
    src_tris = stats["triangles"]
    src_qr = stats["quadRatio"]
    qa_round = int(state.get("qaRound") or 0)
    qa_faults = list((state.get("qa") or {}).get("faults") or [])
    retopo_faults = [f for f in qa_faults if f.get("fix") == "retopo"]

    over_budget = src_tris > int(budget["maxTriangles"])
    low_quads = src_qr < float(budget["quadRatioMin"])
    qa_forced = qa_round > 0 and bool(retopo_faults)
    if qa_forced and (state.get("master") or {}).get("recipePath"):
        from .module_repair import selective_retopologize

        selective = selective_retopologize(state, src_path, stats, budget, ctx)
        if selective:
            return selective

    if qa_forced and state.get("modulePlan") and not (over_budget or low_quads):
        from .module_repair import reconstruct
        repaired = reconstruct(state,src_path,stats,budget,ctx)
        if repaired:
            return repaired

    if not qa_forced and (state.get("master") or {}).get("recipePath"):
        from .game_mesh import retopologize
        candidate = retopologize(state,src_path,stats,budget,ctx)
        if candidate:
            return candidate

    if not (over_budget or low_quads or qa_forced):
        ctx.log(f"retopo: skipped (tris={src_tris} <= {budget['maxTriangles']}, quadRatio={src_qr:.3f})")
        return {
            "low": {
                "path": str(src_path),
                "sourcePath": str(src_path),
                "triangles": src_tris,
                "sourceTriangles": src_tris,
                "quadRatio": src_qr,
                "retopo": False,
                "qaRound": qa_round,
            },
            "history": [{"node": "retopo", "retopo": False, "triangles": src_tris, "qaRound": qa_round}],
        }

    out_dir = ctx.new_dir()
    target_quads, preserve_sharp, optimize_topology, adjustments = _plan_retopo_params(
        stats, budget, qa_round, qa_faults
    )
    longest_m = stats["longest"] or float(state.get("targetLength") or 1.0)
    tex_res = max(512, min(4096, deliver.compute_texture_size(longest_m, budget["texelDensity"], budget["texMax"])))
    max_retries = max(1, int(budget.get("maxRetopoRetries", 3)))
    bump = float(budget.get("retopoBudgetBumpFactor", 1.25))

    attempts: list[dict[str, Any]] = []
    chosen_glb: Path | None = None
    used_quads = target_quads
    cur_quads = target_quads
    reference = _mesh_pivots(src_path)
    source_masks, anchors = _silhouettes(src_path)
    min_iou = stage_quality.load_stage_thresholds("lod")["minSilhouetteIoUPct"]

    # Each quad becomes two triangles in the delivered GLB. Do not
    # keep raising a failed target beyond the hard triangle budget.
    ceiling = max(deliver._QUAD_RETOPO_MIN_FACES, min(150000, int(budget["maxTriangles"]) // 2))
    tried_targets = set()
    for attempt in range(1, max_retries + 1):
        ctx.check_cancelled()
        cur_quads = min(ceiling, max(deliver._QUAD_RETOPO_MIN_FACES, cur_quads))
        if cur_quads in tried_targets:
            break
        tried_targets.add(cur_quads)
        cand_glb = out_dir / f"low_r{qa_round}_a{attempt}.glb"
        refine_args: dict[str, Any] = {
            "op": "quad_retopo",
            "targetFaces": cur_quads,
            "preserveSharp": preserve_sharp,
            "bakeMaps": False,
            "optimizeTopology": optimize_topology,
            "bakeResolution": tex_res,
        }
        try:
            deliver._run_blender_script(
                "blender_refine.py",
                [str(src_path), str(cand_glb), json.dumps(refine_args, ensure_ascii=False)],
                cwd=out_dir,
                error_prefix=tr("四边面重拓扑(第{attempt}次)", attempt=attempt),
                timeout=240.0,
            )
            if not cand_glb.is_file():
                raise RuntimeError("quad_retopo did not write output GLB")
            _verify_mesh_pair(reference, cand_glb)
            cand_stats = _measure_glb_mesh_stats(cand_glb)
            masks, _ = _silhouettes(cand_glb, anchors)
            ious = {
                view: round(float(100 * np.count_nonzero(mask & masks[view])
                            / max(1, np.count_nonzero(mask | masks[view]))), 2)
                for view, mask in source_masks.items()
            }
            attempt_report = {"attempt": attempt, "targetFaces": cur_quads,
                              "triangles": cand_stats["triangles"], "quadRatio": cand_stats["quadRatio"],
                              "silhouetteIoUPct": ious}
            if cand_stats["triangles"] > budget["maxTriangles"]:
                attempts.append({**attempt_report, "error": "triangle_budget"})
                if cur_quads <= deliver._QUAD_RETOPO_MIN_FACES:
                    break
                ceiling = min(ceiling, cur_quads - 1)
                cur_quads = int(cur_quads * budget["maxTriangles"] / cand_stats["triangles"])
                continue
            if cand_stats["quadRatio"] < budget["quadRatioMin"] or min(ious.values()) < min_iou:
                attempts.append({**attempt_report, "error": tr("候选低模的四边面比例或多视角轮廓未达标")})
                cur_quads = min(150000, int(round(cur_quads * bump)))
                continue
            chosen_glb = cand_glb
            used_quads = cur_quads
            attempts.append({**attempt_report, "ok": True})
            break
        except Exception as exc:
            attempts.append({"attempt": attempt, "targetFaces": cur_quads, "error": str(exc)[:300]})
            ctx.check_cancelled()
            # A larger mesh cannot fix a solver timeout. Keep the validated
            # source available for inspection and fail the delivery gate.
            if isinstance(exc, production.BlenderTimeoutError):
                attempts[-1]["timedOut"] = True
                break
            if isinstance(exc, production.QuadSolveError):
                attempts[-1]["solverFailed"] = True
                break
            # Do not retry if Blender binary itself is missing.
            if isinstance(exc, production.ProductionError) and "Blender" in str(exc) and "未找到" in str(exc):
                break
            cur_quads = min(150000, max(deliver._QUAD_RETOPO_MIN_FACES, int(round(cur_quads * bump))))

    if chosen_glb is None:
        # A failed remesh cannot replace an analytic game model with the
        # archive mesh. Preserve the low mesh's independent UV and bake lineage.
        previous = state.get("low") or {}
        if (
            qa_forced and previous.get("method") == "analytic"
            and previous.get("masterSha256") == file_digest(src_path)
            and previous.get("triangles", 0) <= budget["maxTriangles"]
        ):
            from .game_mesh import load_game

            if load_game(state):
                ctx.log("retopo: retained the previous game mesh after unsuccessful remeshing")
                return {
                    "low": {**previous, "reworkRejected": True, "attempts": attempts, "qaRound": qa_round},
                    "history": [{"node": "retopo", "reworkRejected": True, "method": "analytic"}],
                }
        errs = "；".join(
            tr("第{attempt}次（目标 {targetFaces} 面）：{error}",
               attempt=a.get("attempt"), targetFaces=a.get("targetFaces"), error=a.get("error"))
            for a in attempts
        )
        if not any("silhouetteIoUPct" in a or a.get("timedOut") or a.get("solverFailed") for a in attempts):
            raise Problem(500, tr("四边面重拓扑失败：{errs}", errs=errs))
        ctx.doubt({"nodeId": "retopo", "tool": "shape", "what": tr("低模候选未达标，已保留原模型：{errs}", errs=errs)})
        return {
            "low": {"path": str(src_path), "sourcePath": str(src_path), "retopo": False,
                    "triangles": src_tris, "quadRatio": src_qr, "attempts": attempts,
                    "rejected": True, "preserveSharp": preserve_sharp, "qaRound": qa_round},
            "history": [{"node": "retopo", "retopo": False, "rejected": True}],
        }

    low_stats = cand_stats
    ctx.log(
        f"retopo: round={qa_round} {src_tris} -> {low_stats['triangles']} tris "
        f"(quadRatio={low_stats['quadRatio']:.3f}, targetFaces={used_quads})"
    )
    return {
        "low": {
            "path": str(chosen_glb),
            "sourcePath": str(src_path),
            "triangles": low_stats["triangles"],
            "sourceTriangles": src_tris,
            "quadRatio": low_stats["quadRatio"],
            "targetFaces": used_quads,
            "preserveSharp": preserve_sharp,
            "retopo": True,
            "qaRound": qa_round,
            "usedFaults": retopo_faults if qa_round > 0 else [],
            "adjustments": adjustments,
            "attempts": attempts,
        },
        "history": [{
            "node": "retopo",
            "retopo": True,
            "triangles": low_stats["triangles"],
            "qaRound": qa_round,
        }],
    }


def review_retopo(state: Model3DState) -> InterruptRequest:
    low = state.get("low") or {}
    summary = (
        tr("已完成重拓扑，当前低模 {tris} 个三角面。", tris=low.get("triangles") or 0)
        if low.get("retopo")
        else tr("面数与四边面比例均符合预算，已跳过重拓扑（{tris} 面）。", tris=low.get("triangles") or 0)
    )
    return {
        "kind": "form_confirm",
        "title": tr("重拓扑结果"),
        "summary": summary,
        "items": [],
        "assetId": (state.get("master") or {}).get("assetId"),
        "options": [
            {"action": "approve", "label": tr("继续"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"low": low},
    }


# ---------------------------------------------------------------------------
# Node 4: bake — high-to-low texture baking with deliver.py resolution rules
# ---------------------------------------------------------------------------

@master_source.preserved
def bake(state: Model3DState) -> dict[str, Any]:
    """Bake high-poly maps onto the low-poly mesh at `deliver.compute_texture_size`; skip if not reduced."""
    ctx = gates.context()
    ctx.check_cancelled()
    low = state.get("low") or {}
    low_path = _latest_model_path(state, prefer=("low", "repaired", "master"))
    high_path = _latest_model_path(state, prefer=("repaired", "master"))
    if low_path is None or high_path is None:
        raise Problem(422, tr("缺少高模或低模文件，无法执行贴图烘焙"))
    if low.get("method")=="analytic":
        from .game_surface import project
        changed = low.get("changedPrototypes")
        return project(
            state,
            ctx,
            high_path,
            changed_prototypes=set(changed) if isinstance(changed, list) and changed else None,
        )

    budget = _effective_budget(state)
    stats = _measure_glb_mesh_stats(low_path)
    longest_m = stats["longest"] or float(state.get("targetLength") or 1.0)
    tex_size = deliver.compute_texture_size(longest_m, budget["texelDensity"], budget["texMax"])

    if not low.get("retopo"):
        ctx.log(f"bake: skipped (no mesh reduction), keeping source textures (target resolution {tex_size})")
        return {
            "baked": {
                "baked": False,
                "skipped": True,
                "path": str(low_path),
                "highPath": str(high_path),
                "resolution": tex_size,
                "texelDensity": budget["texelDensity"],
                "texMax": budget["texMax"],
                "reason": "no_reduction",
            },
            "history": [{"node": "bake", "baked": False, "skipped": True, "resolution": tex_size}],
        }

    out_dir = ctx.new_dir()
    baked_glb = out_dir / "baked.glb"
    reference = _mesh_pivots(high_path)
    _verify_mesh_pair(reference, low_path)
    meta = _run_blender_high_to_low_bake(
        high_path,
        low_path,
        baked_glb,
        tex_size,
        out_dir,
        cancel_event=ctx.cancel,
        placement_limits=_placement_texture_limits(state),
    )
    _verify_mesh_pair(reference, baked_glb)
    ctx.log(f"bake: baked high->low at {tex_size}px -> {baked_glb.name}")
    return {
        "baked": {
            "baked": True,
            "skipped": False,
            "path": str(baked_glb),
            "highPath": str(high_path),
            "lowPath": str(low_path),
            "resolution": tex_size,
            "texelDensity": budget["texelDensity"],
            "texMax": budget["texMax"],
            "parts": meta.get("parts") or [],
        },
        "history": [{"node": "bake", "baked": True, "skipped": False, "resolution": tex_size}],
    }


def review_bake(state: Model3DState) -> InterruptRequest:
    b = state.get("baked") or {}
    summary = (
        tr("未进行减面重拓扑，直接保留原始高模贴图（建议分辨率 {res}px）。", res=b.get("resolution") or 0)
        if b.get("skipped")
        else tr("已完成高模到低模贴图烘焙，分辨率 {res}px。", res=b.get("resolution") or 0)
    )
    return {
        "kind": "form_confirm",
        "title": tr("贴图烘焙结果"),
        "summary": summary,
        "items": [],
        "assetId": (state.get("master") or {}).get("assetId"),
        "options": [
            {"action": "approve", "label": tr("继续"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"baked": b},
    }


# ---------------------------------------------------------------------------
# Node 5: lod — build_engine_lods, drop thin=True from LOD2 on, keep transparent separate
# ---------------------------------------------------------------------------

@master_source.preserved
def lod(state: Model3DState) -> dict[str, Any]:
    """Generate LOD0–LOD2 via `engine_lods.build_engine_lods`, dropping `thin=True` nodes from LOD2 on."""
    ctx = gates.context()
    ctx.check_cancelled()
    if (state.get("baked") or {}).get("pendingPaint"):
        raise master_source._failure()
    src_path = _latest_model_path(state, prefer=("baked", "low", "repaired", "master"))
    lod_checkpoint.check_input(state, src_path)
    if src_path is None:
        raise Problem(422, tr("缺少待生成 LOD 的模型文件"))

    budget = _effective_budget(state)
    lod_budget = int(budget["maxTriangles"])
    src_stats = _measure_glb_mesh_stats(src_path)
    out_dir = ctx.new_dir()
    base_dir = out_dir / "_base"

    budget_relaxed = False
    analytic = None
    if state.get("modulePlan") or (state.get("low") or {}).get("method")=="analytic":
        from . import module_lods

        try:
            analytic = module_lods.build(state, src_path, base_dir, src_stats["triangles"], lod_budget,
                                         ctx.check_cancelled)
        except (Problem, ValueError, KeyError, OSError, ArithmeticError) as exc:
            ctx.log(f"LOD: using mesh reduction after parametric rebuild failed: {str(exc)[:240]}")
    try:
        base_report = analytic or engine_lods.build_engine_lods(
            src_path, base_dir, budget=lod_budget, include_colliders=False
        )
    except Problem as exc:
        if exc.code == "LOD0_OVER_BUDGET":
            # Allow QA to inspect and loop back to retopo rather than crashing the delivery run.
            base_report = engine_lods.build_engine_lods(
                src_path, base_dir, budget=max(1, src_stats["triangles"]), include_colliders=False
            )
            budget_relaxed = True
        else:
            raise

    # Bind the exact inputs to the later inspection and packaging stages.
    level_sources = [base_dir / f"lod{i}.glb" for i in range(3)]

    src_doc = _load_glb(src_path)
    # Analytic levels preserve independent pivots and simplify details per
    # operation. A whole thin moving member must not disappear at distance.
    thin_names = set() if analytic else _thin_node_names(state, src_doc.gltf)
    dropped_thin: list[str] = []
    warnings = list(base_report.get("warnings") or [])
    levels = [dict(lv) for lv in (base_report.get("lods") or [])]

    if thin_names:
        filtered_src = out_dir / "_lod2_source_no_thin.glb"
        dropped_thin = _filter_glb_nodes(src_path, filtered_src, thin_names)
        if dropped_thin:
            lod2_dir = out_dir / "_lod2_filtered"
            filt_stats = _measure_glb_mesh_stats(filtered_src)
            try:
                lod2_report = engine_lods.build_engine_lods(
                    filtered_src, lod2_dir, budget=lod_budget, include_colliders=False
                )
            except Problem as exc:
                if exc.code != "LOD0_OVER_BUDGET":
                    raise
                lod2_report = engine_lods.build_engine_lods(
                    filtered_src, lod2_dir, budget=max(1, filt_stats["triangles"]), include_colliders=False
                )
            level_sources[2] = lod2_dir / "lod2.glb"
            far_entry = dict(lod2_report["lods"][2])
            levels[2] = far_entry
            warnings.extend(lod2_report.get("warnings") or [])
        else:
            warnings.append(tr("所有可见部件均标记为细长件，LOD2 无法全部剔除，已保留原网格。"))
            ctx.doubt({
                "what": tr("模型所有部件均标记为细长件，无法在 LOD2 剔除全部细件，已保留完整网格"),
                "nodeId": "lod",
                "tool": "part",
            })

    lod_paths: list[Path] = []
    for i, lv in enumerate(levels):
        fp = out_dir / f"lod{i}.glb"
        expected = (state.get("baked") or {}).get("sha256") if analytic and i == 0 else None
        lv["sha256"] = lod_checkpoint.copy_level(level_sources[i], fp, expected)
        lv["path"] = str(fp)
        if lv["level"] == 0 and budget_relaxed:
            lv["target"] = lod_budget
            lv["withinBudget"] = lv["triangles"] <= lod_budget
        lod_paths.append(fp)

    # Prune temporary thin-filtered intermediates after final LOD0..2 are verified (keep _base for checkpoint recovery).
    if thin_names and dropped_thin:
        prune_superseded_intermediates(
            [
                out_dir / "_lod2_source_no_thin.glb",
                out_dir / "_lod2_filtered" / "lod0.glb",
                out_dir / "_lod2_filtered" / "lod1.glb",
            ],
            keep=lod_paths,
        )

    material_source = _latest_model_path(state, prefer=("master", "repaired")) or src_path
    transparent_check = _inspect_transparent_separation(
        material_source, lod_paths, dropped_from_lod2=set(dropped_thin)
    )
    if not transparent_check["separated"]:
        ctx.doubt({
            "what": tr("LOD 透明材质与不透明材质分离核对异常：{issues}", issues="; ".join(transparent_check["issues"])),
            "nodeId": "lod",
            "tool": "texture",
        })

    base_tris = max(1, levels[0]["triangles"])
    target_ratios = [1.0 if i == 0 else min(1.0, lv["target"] / float(base_tris)) for i, lv in enumerate(levels)]
    try:
        lod_quality=delivery_checks.levels(ctx,lod_paths,target_ratios,state=state,
                                          analytic=(state.get("low") or {}).get("method")=="analytic")
    except (OSError,ValueError,RuntimeError,KeyError,ArithmeticError) as exc:
        ctx.check_cancelled()
        # QA retries an unavailable measurement and marks it as not run
        # if the observer still cannot inspect the complete chain.
        ctx.log(f"lod: visual inspection unavailable ({str(exc)[:180]})")
        lod_quality={"passed":False,"unavailable":True,"defects":[str(exc)[:180]]}

    ctx.log(
        f"lod: built {len(levels)} levels ({[lv['triangles'] for lv in levels]} tris, "
        f"droppedThin={dropped_thin})"
    )
    return {
        "lods": {
            "dir": str(out_dir),
            "lod0Path": str(out_dir / "lod0.glb"),
            "paths": [str(p) for p in lod_paths],
            "levels": levels,
            "budget": lod_budget,
            "sourceTriangles": int(base_report["sourceTriangles"]),
            "droppedThinNodes": dropped_thin,
            "transparentMaterials": transparent_check["transparentMaterials"],
            "transparentSeparated": transparent_check["separated"],
            "materialIssues": transparent_check["issues"],
            "editorCompatible": bool(base_report.get("editorCompatible")) and not dropped_thin,
            "lodQuality": lod_quality,
            "warnings": list(dict.fromkeys(warnings)),
        },
        "history": [{"node": "lod", "levels": len(levels), "droppedThin": len(dropped_thin)}],
    }


def review_lod(state: Model3DState) -> InterruptRequest:
    lods = state.get("lods") or {}
    tris = " / ".join(f"LOD{lv['level']}:{lv['triangles']}" for lv in (lods.get("levels") or []))
    return {
        "kind": "form_confirm",
        "title": tr("多级 LOD 生成结果"),
        "summary": tr("已生成各档 LOD（{tris}）。", tris=tris or "-"),
        "items": [],
        "assetId": (state.get("master") or {}).get("assetId"),
        "options": [
            {"action": "approve", "label": tr("继续"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"lods": lods},
    }


# ---------------------------------------------------------------------------
# Node 6: collider — build_model_colliders, fallback to box per part + doubt
# ---------------------------------------------------------------------------

@master_source.preserved
@lod_checkpoint.verified
def collider(state: Model3DState) -> dict[str, Any]:
    """Generate convex colliders via `collider_decomp.build_model_colliders`; fall back to boxes on failure."""
    ctx = gates.context()
    ctx.check_cancelled()
    src_path = _latest_model_path(state, prefer=("lods", "baked", "low", "repaired", "master"))
    if src_path is None:
        raise Problem(422, tr("缺少模型文件，无法生成碰撞体"))

    out_dir = ctx.new_dir()
    col_path = out_dir / "colliders.json"
    parts_info = _extract_collider_parts(src_path)
    # Merge only known rigid placements. Imported or independently moving
    # nodes remain separate, including fixed children of moving assemblies.
    specs=state.get("components") or {}
    if not specs and (state.get("low") or {}).get("method")=="analytic":
        from .game_mesh import load_game
        specs=load_game(state)["components"]
    static={p["id"] for c in specs.values() if c and not c.get("joint")
            for p in c.get("placements",[]) if p.get("id")}
    static.difference_update(_collect_declared_joints(state,ctx.store))
    for part in parts_info:
        if part["name"] in static:
            part["rigidGroup"]="static"

    if not parts_info:
        col_path.write_text(json.dumps({"colliders": [], "fallback": True}, ensure_ascii=False), encoding="utf-8")
        ctx.doubt({
            "what": tr("模型中没有可用于生成碰撞体的可见部件，已输出空碰撞体清单，请人工核对"),
            "nodeId": "collider",
            "tool": "part",
        })
        return {
            "colliders": {"path": str(col_path), "colliders": [], "pieceCount": 0, "fallback": True},
            "history": [{"node": "collider", "pieces": 0, "fallback": True}],
        }

    fallback = False
    error_text: str | None = None
    try:
        colliders_list, decomp = collider_decomp.build_model_colliders(parts_info)
    except Exception as exc:
        logger.warning("build_model_colliders failed on %s, falling back to boxes: %s", src_path, exc)
        ctx.log(f"collider: convex decomposition failed ({exc}); using one box per part")
        fallback = True
        error_text = str(exc)[:300]
        colliders_list = _box_colliders_per_part(parts_info)
        decomp = {"decomposedParts": [], "pieceCount": len(colliders_list), "fallback": True}
        ctx.doubt({
            "what": tr("自动凸包碰撞体生成失败，已退回为每个部件一个包围盒碰撞体，请在引擎中复核碰撞范围"),
            "nodeId": "collider",
            "tool": "part",
        })

    col_path.write_text(
        json.dumps({"colliders": colliders_list, **({"fallback": True} if fallback else {})},
                   ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    quality: dict[str, Any] | None = None
    try:
        quality = delivery_checks.collision(ctx,src_path,colliders_list)
    except Exception as exc:
        logger.warning("check_collision failed during collider node: %s", exc)
        ctx.log(f"collider: collision quality check failed: {str(exc)[:240]}")
        quality = {"passed": False, "unavailable": True, "error": str(exc)[:300]}

    return {
        "colliders": {
            "path": str(col_path),
            "colliders": colliders_list,
            "pieceCount": len(colliders_list),
            "fallback": fallback,
            **({"error": error_text} if error_text else {}),
            "decomposition": decomp,
            "quality": quality,
        },
        "history": [{"node": "collider", "pieces": len(colliders_list), "fallback": fallback}],
    }


def review_collider(state: Model3DState) -> InterruptRequest:
    col = state.get("colliders") or {}
    summary = (
        tr("凸包分解失败，已按部件生成 {n} 个包围盒碰撞体。", n=col.get("pieceCount") or 0)
        if col.get("fallback")
        else tr("已生成 {n} 块凸包碰撞体。", n=col.get("pieceCount") or 0)
    )
    return {
        "kind": "form_confirm",
        "title": tr("碰撞体生成结果"),
        "summary": summary,
        "items": [],
        "assetId": (state.get("master") or {}).get("assetId"),
        "options": [
            {"action": "approve", "label": tr("继续"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"colliders": col},
    }


# ---------------------------------------------------------------------------
# Node 7: qa — stage_quality checks, check_export_roundtrip, run_light_check
# ---------------------------------------------------------------------------

def _complete_lod_paths(lods: dict[str, Any]) -> list[Path]:
    paths = [Path(p) for p in lods.get("paths") or [] if p]
    if len(paths) != 3 or not all(p.is_file() and p.stat().st_size for p in paths):
        return []
    if len({p.resolve() for p in paths}) != 3:
        return []
    if lods.get("lod0Path") and paths[0].resolve() != Path(lods["lod0Path"]).resolve():
        return []
    levels = lods.get("levels") or []
    if levels and [lv.get("level") for lv in levels] != [0, 1, 2]:
        return []
    for path, level in zip(paths, levels):
        if level.get("path") and Path(level["path"]).resolve() != path.resolve():
            return []
    return paths


def _fault(check: str, part: str, what: str, fix: str) -> dict[str, str]:
    return {
        "check": check,
        "part": part,
        "what": what,
        "fix": "retopo" if fix == "retopo" else "none",
    }


def _collect_material_plan(state: Model3DState) -> dict[str, Any]:
    plan: dict[str, Any] = {}
    for cid, part in (state.get("built") or {}).items():
        if isinstance(part, dict) and isinstance(part.get("materials"), dict):
            for k, v in part["materials"].items():
                plan[str(k)] = v
    return plan


@master_source.preserved
@lod_checkpoint.verified
def qa(state: Model3DState) -> dict[str, Any]:
    """Run all delivery quality checks; any check that could not run is listed in `notRun` and never passes."""
    ctx = gates.context()
    ctx.check_cancelled()
    glb_path = _latest_model_path(state, prefer=("lods", "baked", "low", "repaired", "master"))
    if glb_path is None:
        raise Problem(422, tr("缺少待体检的模型文件"))

    analytic=(state.get("low") or {}).get("method")=="analytic"
    with delivery_checks.inspection_jobs(ctx,glb_path,analytic=analytic) as (digest,submit):
        result=_inspect_delivery(state,ctx,glb_path,submit)
        result["qa"]["modelSha256"]=digest
        paths = _complete_lod_paths(state.get("lods") or {})
        if paths:
            result["qa"]["lodSha256"] = [digest, file_digest(paths[1]), file_digest(paths[2])]
        return result


def _internal_joint_mesh(state, path):
    """Use the bounded authoring geometry reader only for internal assets.

    Older rejected retries kept the original high model as a diagnostic
    preview. Verify it against the archived recipe before joint inspection.
    Imported assets still use the public sampling limit.
    """
    low = state.get("low") or {}
    if low.get("method") == "analytic":
        return True
    master = state.get("master") or {}
    return bool(low.get("rejected") and master.get("recipePath") and master_source.load_recipe(master, path))


def _run_rig_handoff_check(state: Model3DState, ctx: Any, glb_path: Path) -> dict[str, Any]:
    """Run `rig_linter.diagnose_asset` handoff validation for explicit `organic_character` assets."""
    from ... import rig_linter

    store = getattr(ctx, "store", None)
    sha = file_digest(glb_path)
    asset_id = f"glb-{sha}"
    master = state.get("master") or {}
    if store is None:
        return {
            "assetType": "organic_character",
            "checked": False,
            "rigged": False,
            "motionStudioReady": False,
            "needsRigging": True,
            "status": "unavailable",
            "diagnostic": tr("缺少资产库上下文，跳过骨架体检"),
            "issues": [],
        }

    # Ensure the exact inspected GLB is addressable by store for `rig_linter.diagnose_asset`.
    target_id: str | None = None
    if master.get("assetId") and master.get("sha256") == sha:
        target_id = str(master["assetId"])
    else:
        try:
            store.asset(asset_id)
            target_id = asset_id
        except Problem:
            rec = store.import_path(
                glb_path,
                source="local",
                operation={"kind": "rig_handoff_probe", "workflowIntermediate": True, "sha256": sha},
                name=f"{_safe_name(state.get('name'), 'character')}_rig_probe.glb",
                category="rigged_char",
                tags=["rig_probe", "character"],
            )
            target_id = rec["id"]

    try:
        report = rig_linter.diagnose_asset(store, target_id)
    except Exception as exc:
        gltf = _load_glb(glb_path).gltf
        has_skins = bool(gltf.get("skins"))
        return {
            "assetType": "organic_character",
            "assetId": target_id,
            "checked": False,
            "rigged": has_skins,
            "motionStudioReady": False,
            "needsRigging": not has_skins,
            "status": "unavailable",
            "error": str(exc)[:300],
            "diagnostic": tr("骨架体检未运行（{reason}），请在动作工坊导入前复核绑定状态", reason=str(exc)[:180]),
            "issues": [],
        }

    issues = list(report.get("issues") or [])
    bone_count = int(report.get("boneCount") or 0)
    skeleton_kind = str(report.get("skeletonKind") or "none")
    no_armature = (skeleton_kind == "none" or bone_count <= 0 or any(i.get("code") == "NO_ARMATURE" for i in issues))
    rigged = not no_armature
    passed = bool(report.get("pass")) and rigged
    if no_armature:
        status = "needs_rigging"
        diagnostic = tr("角色模型没有骨骼，还不能套用动作工坊的动作。人形角色可以在 3D 模型工坊的检查器里自动绑骨；其他体型请在 Blender 等软件里绑定骨骼和蒙皮，再把带骨骼的模型导入")
    elif passed:
        status = "ready"
        diagnostic = tr("已通过骨架与蒙皮体检（{kind}），可直接送入动作工坊重定向", kind=skeleton_kind)
    else:
        status = "needs_rig_repair"
        diagnostic = tr("角色骨架体检发现 {n} 项问题，建议清洗蒙皮/修复后再进入动作工坊", n=len(issues))
    return {
        "assetType": "organic_character",
        "assetId": target_id,
        "checked": True,
        "rigged": rigged,
        "motionStudioReady": passed,
        "needsRigging": no_armature,
        "healthScore": report.get("healthScore"),
        "skeletonKind": skeleton_kind,
        "boneCount": bone_count,
        "restPose": report.get("restPose"),
        "status": status,
        "diagnostic": diagnostic,
        "issues": issues,
        "raw": report,
    }


def _inspect_delivery(state,ctx,glb_path,submit):
    out_dir = ctx.new_dir()
    budget = _effective_budget(state)
    qa_round = int(state.get("qaRound") or 0)
    engines = [str(e).strip().lower() for e in (state.get("engines") or ["generic"]) if str(e).strip()]
    expected_engine = engines[0] if engines else "gltf"
    raw_joints = _collect_declared_joints(state, ctx.store)
    probe=submit(lambda:_run_export_roundtrip_probe(glb_path,out_dir/"roundtrip",engines,cancel_event=ctx.cancel))

    from .blockout import concept_projection, part_camera_direction

    reference = state.get("conceptPath")
    direction = part_camera_direction(state.get("camera") or {}, {}) if reference else None
    projection = concept_projection(state["camera"]) if direction else None
    inspect = delivery_checks.once(lambda: delivery_audit.inspect_surfaces(glb_path))

    def render_lights():
        return material_process.run_light_check(
            glb_path,
            out_dir / "light_check",
            material_plan=_collect_material_plan(state) or None,
            mode="quick",
            inspected_surfaces=inspect,
            cancel_event=ctx.cancel,
            **({"concept_camera_dir": direction} if direction else {}),
            **({"concept_projection": projection} if projection else {}),
        )

    lights = submit(render_lights)

    faults: list[dict[str, str]] = []
    not_run: list[dict[str, str]] = []
    checks_summary: dict[str, dict[str, Any]] = {}

    if (state.get("low") or {}).get("rejected"):
        faults.append(_fault("topology", "", tr("重拓扑未产出合格低模，保留了原模型"), "none"))
    # 1. Scale & pivots
    try:
        sp = stage_quality.check_scale_and_pivots(
            glb_path,
            expected_engine=expected_engine if expected_engine in ("gltf", "godot", "unity", "unreal") else "gltf",
            joints=raw_joints or None,
            expected_longest=float(state["targetLength"]) if state.get("targetLength") else None,
        )
        checks_summary["scale_pivots"] = {"status": "passed" if sp["passed"] else "failed", "report": sp}
        if not sp["passed"]:
            metrics = sp.get("metrics") or {}
            bad_scale = {n["name"] for n in (metrics.get("nonUnitNodes") or []) if n.get("name")}
            bad_piv = {p["name"] for p in (metrics.get("parts") or []) if p.get("pivotOutsideBox")}
            bad_axis = {v["name"] for v in (metrics.get("pivotAxisViolations") or []) if v.get("name")}
            for chk in sp.get("checks") or []:
                if chk.get("passed"):
                    continue
                cname = chk.get("name")
                detail = str(chk.get("detail") or cname)
                if cname == "unit_scale" and bad_scale:
                    for part in sorted(bad_scale):
                        faults.append(_fault("scale_pivots", part, detail, "none"))
                elif cname == "part_pivots" and (bad_piv or bad_axis):
                    for part in sorted(bad_piv | bad_axis):
                        faults.append(_fault("scale_pivots", part, detail, "none"))
                else:
                    faults.append(_fault("scale_pivots", "", f"{cname}: {detail}", "none"))
    except Exception as exc:
        not_run.append({"check": "scale_pivots", "reason": str(exc)[:300]})
        checks_summary["scale_pivots"] = {"status": "not_run", "reason": str(exc)[:300]}

    # 2. Topology & triangle budget
    require_closed = asset_type_of(state) != "cutout_foliage"
    try:
        topo = stage_quality.check_topology(
            glb_path,
            category=budget["category"],
            platform=budget["platform"],
            max_triangles=int(budget["maxTriangles"]),
            require_closed=require_closed,
        )
        checks_summary["topology"] = {"status": "passed" if topo["passed"] else "failed", "report": topo}
        if not topo["passed"]:
            parts_metrics = (topo.get("metrics") or {}).get("parts") or []
            key_for_check = {
                "non_manifold_edges": "nonManifoldEdges",
                "closed_watertight": "boundaryEdges",
                "duplicate_faces": "duplicateFaces",
                "interior_faces": "interiorFaces",
                "degenerate_faces": "degenerateFaces",
                "outward_normals": "inwardFaces",
            }
            for chk in topo.get("checks") or []:
                if chk.get("passed"):
                    continue
                cname = str(chk.get("name") or "")
                detail = str(chk.get("detail") or cname)
                mkey = key_for_check.get(cname)
                offenders = [str(p["name"]) for p in parts_metrics if mkey and p.get(mkey, 0) > 0]
                if offenders:
                    for part in offenders:
                        faults.append(_fault("topology", part, f"{cname}: {detail}", "retopo"))
                else:
                    faults.append(_fault("topology", "", f"{cname}: {detail}", "retopo"))
    except Exception as exc:
        not_run.append({"check": "topology", "reason": str(exc)[:300]})
        checks_summary["topology"] = {"status": "not_run", "reason": str(exc)[:300]}

    # 3. UVs
    try:
        uv_rep = stage_quality.check_uvs(
            glb_path,
            platform=budget["platform"],
            target_texel_density=float(budget["texelDensity"]),
        )
        checks_summary["uv"] = {"status": "passed" if uv_rep["passed"] else "failed", "report": uv_rep}
        if not uv_rep["passed"]:
            for defect in uv_rep.get("defects") or []:
                faults.append(_fault("uv", "", str(defect), "none"))
    except Exception as exc:
        not_run.append({"check": "uv", "reason": str(exc)[:300]})
        checks_summary["uv"] = {"status": "not_run", "reason": str(exc)[:300]}

    # 4. Textures & surface maps (`delivery_audit.audit_delivery` + `material_process.measure_glb_texel_density`)
    try:
        audit = inspect().report
        tex_dens = material_process.measure_glb_texel_density(glb_path)
        surf = audit.get("surfaceMaterials") or {}
        tex_issues = list((state.get("lods") or {}).get("materialIssues") or [])
        color_checks = audit.get("colorChecks") or {}
        if (state.get("low") or {}).get("method") == "analytic" and color_checks.get("passed") is not True:
            reasons = [k for k, check in color_checks.items() if isinstance(check, dict) and not check.get("passed")]
            tex_issues.append(tr("成品表面检查未通过") + " " + ", ".join(reasons))
        baked = state.get("baked") or {}
        if baked.get("baked"):
            expected = set(_mesh_pivots(glb_path))
            parts = baked.get("parts") or []
            if len(parts) != len(expected) or {p["name"] for p in parts} != expected:
                tex_issues.append(tr("烘焙报告中的网格与交付网格不一致"))
            for part in parts:
                quality = part.get("bakeQuality") or {}
                if (int(quality.get("activeUVPixels") or 0) <= 0
                        or not 0.998 <= float(quality.get("projectionHitRatio", 0)) <= 1
                        or not 0 <= float(quality.get("errorPixelRatio", 1)) <= 0.002):
                    tex_issues.append(tr("部件 {name} 缺少有效法线烘焙报告或投射质量未达标", name=part["name"]))
        if int(surf.get("invalidMapCount") or 0) > 0:
            tex_issues.append(f"invalidMapCount={surf['invalidMapCount']}")
        if int(audit.get("zeroAreaTexturedUVs") or 0) > 0:
            tex_issues.append(f"zeroAreaTexturedUVs={audit['zeroAreaTexturedUVs']}")
        checks_summary["textures"] = {
            "status": "passed" if not tex_issues else "failed",
            "texelsPerMetre": tex_dens.get("texelsPerMetre"),
            "textureSets": tex_dens.get("textureSets"),
            "colorChecks":audit.get("colorChecks"),
            "invalidMapCount": surf.get("invalidMapCount", 0),
            "zeroAreaTexturedUVs": audit.get("zeroAreaTexturedUVs", 0),
            "issues": tex_issues,
        }
        for issue in tex_issues:
            faults.append(_fault("textures", "", issue, "none"))
    except Exception as exc:
        not_run.append({"check": "textures", "reason": str(exc)[:300]})
        checks_summary["textures"] = {"status": "not_run", "reason": str(exc)[:300]}

    # 5. LOD chain
    lods_state = state.get("lods") or {}
    lod_paths = _complete_lod_paths(lods_state)
    if lod_paths:
        try:
            levels = lods_state.get("levels") or []
            if len(levels) == len(lod_paths) and levels[0].get("triangles"):
                base_tris = max(1, int(levels[0]["triangles"]))
                ratios = [
                    1.0 if i == 0 else min(1.0, int(lv.get("target") or base_tris) / float(base_tris))
                    for i, lv in enumerate(levels)
                ]
            else:
                ratios = None
            lod_rep=delivery_checks.levels(ctx,lod_paths,ratios,state=state,
                                            analytic=(state.get("low") or {}).get("method")=="analytic")
            checks_summary["lod"] = {"status": "passed" if lod_rep["passed"] else "failed", "report": lod_rep}
            if not lod_rep["passed"]:
                for defect in lod_rep.get("defects") or []:
                    fix = "retopo" if str(defect).startswith(("ratio_accuracy:", "silhouette_at_screen_size:", "no_new_holes:")) else "none"
                    faults.append(_fault("lod", "", str(defect), fix))
        except Exception as exc:
            not_run.append({"check": "lod", "reason": str(exc)[:300]})
            checks_summary["lod"] = {"status": "not_run", "reason": str(exc)[:300]}
    else:
        reason = tr("缺少独立的 LOD0、LOD1 或 LOD2 文件")
        not_run.append({"check": "lod", "reason": reason})
        checks_summary["lod"] = {"status": "not_run", "reason": reason}

    # 6. Colliders
    col_state = state.get("colliders") or {}
    col_list = col_state.get("colliders")
    col_read_err: str | None = None
    if col_list is None and col_state.get("path") and Path(str(col_state["path"])).is_file():
        try:
            col_list = json.loads(Path(str(col_state["path"])).read_text(encoding="utf-8")).get("colliders")
        except Exception as exc:
            col_read_err = f"collider file unreadable: {str(exc)[:260]}"
            col_list = None
    if col_read_err is not None:
        not_run.append({"check": "collision", "reason": col_read_err})
        checks_summary["collision"] = {"status": "not_run", "reason": col_read_err}
    elif isinstance(col_list, list) and col_list:
        try:
            col_rep = delivery_checks.collision(ctx,glb_path,col_list)
            checks_summary["collision"] = {"status": "passed" if col_rep["passed"] else "failed", "report": col_rep}
            if not col_rep["passed"]:
                for defect in col_rep.get("defects") or []:
                    faults.append(_fault("collision", "", str(defect), "none"))
        except Exception as exc:
            not_run.append({"check": "collision", "reason": str(exc)[:300]})
            checks_summary["collision"] = {"status": "not_run", "reason": str(exc)[:300]}
    else:
        not_run.append({"check": "collision", "reason": "no colliders generated"})
        checks_summary["collision"] = {"status": "not_run", "reason": "no colliders generated"}

    # 7. Joints (only when joints are declared on this asset)
    if raw_joints:
        try:
            internal = _internal_joint_mesh(state, glb_path)
            j_rep = (delivery_checks.joints(ctx,glb_path,raw_joints) if internal
                     else stage_quality.check_joints(glb_path,raw_joints))
            checks_summary["joints"] = {"status": "passed" if j_rep["passed"] else "failed", "report": j_rep}
            if not j_rep["passed"]:
                for row in (j_rep.get("metrics") or {}).get("joints") or []:
                    if not row.get("passed"):
                        faults.append(_fault("joints", str(row.get("name") or ""), "; ".join(j_rep.get("defects") or []), "none"))
                if not any(f["check"] == "joints" for f in faults):
                    for defect in j_rep.get("defects") or []:
                        faults.append(_fault("joints", "", str(defect), "none"))
        except Exception as exc:
            not_run.append({"check": "joints", "reason": str(exc)[:300]})
            checks_summary["joints"] = {"status": "not_run", "reason": str(exc)[:300]}
    else:
        checks_summary["joints"] = {"status": "not_applicable"}

    # 8. Export roundtrip (`stage_quality.check_export_roundtrip`)
    try:
        rows = probe()
        if not rows:
            raise RuntimeError("export roundtrip probe returned no results")
        rt_reports: list[dict[str, Any]] = []
        rt_all_passed = True
        for row in rows:
            rt = stage_quality.check_export_roundtrip(
                row["expected"],
                row["reimported"],
                fmt=str(row["format"]),
                engine=str(row["engine"]),
            )
            fbx_artifact.record(out_dir, row, rt)
            rt_reports.append(rt)
            if not rt["passed"]:
                rt_all_passed = False
                for chk in rt.get("checks") or []:
                    if chk.get("passed"):
                        continue
                    cname = str(chk.get("name") or "")
                    fix = "none"
                    faults.append(
                        _fault("export_roundtrip", "", f"{row['engine']}/{row['format']} {cname}: {chk.get('detail')}", fix)
                    )
        checks_summary["export_roundtrip"] = {
            "status": "passed" if rt_all_passed else "failed",
            "reports": rt_reports,
            **({"artifactVersion": 1} if any("file" in rt for rt in rt_reports) else {}),
        }
    except Exception as exc:
        logger.warning("export_roundtrip check could not run: %s", exc)
        not_run.append({"check": "export_roundtrip", "reason": str(exc)[:300]})
        checks_summary["export_roundtrip"] = {"status": "not_run", "reason": str(exc)[:300]}

    # 9. Light check (`material_process.run_light_check`)
    try:
        light_rep = lights()
        light_passed = bool(light_rep.get("passed"))
        checks_summary["light_check"] = {"status": "passed" if light_passed else "failed", "report": light_rep}
        if not light_passed:
            untextured = list(light_rep.get("untexturedParts") or [])
            for part in untextured:
                faults.append(_fault("light_check", str(part), f"untextured part: {part}", "none"))
            for msg in light_rep.get("failures") or []:
                faults.append(_fault("light_check", "", str(msg), "none"))
            if not any(f["check"] == "light_check" for f in faults):
                faults.append(_fault("light_check", "", "light check failed", "none"))
    except Exception as exc:
        logger.warning("run_light_check could not run: %s", exc)
        not_run.append({"check": "light_check", "reason": str(exc)[:300]})
        checks_summary["light_check"] = {"status": "not_run", "reason": str(exc)[:300]}

    # 10. Organic / Character rig handoff check (`rig_linter.diagnose_asset`)
    rig_report: dict[str, Any] | None = None
    if asset_type_of(state) == "organic_character":
        rig_report = _run_rig_handoff_check(state, ctx, glb_path)
        if rig_report["status"] == "ready":
            checks_summary["rig_handoff"] = {"status": "passed", "report": rig_report}
        elif rig_report["status"] in ("needs_rigging", "unavailable"):
            # Clear non-fatal diagnostic when an unrigged character mesh still needs rigging.
            checks_summary["rig_handoff"] = {
                "status": rig_report["status"],
                "nonFatal": True,
                "report": rig_report,
            }
        else:
            has_error = any(i.get("severity") == "error" for i in rig_report.get("issues") or [])
            checks_summary["rig_handoff"] = {
                "status": "failed" if has_error else "warning",
                "nonFatal": not has_error,
                "report": rig_report,
            }
            if has_error:
                for item in rig_report.get("issues") or []:
                    if item.get("severity") == "error":
                        faults.append(_fault("rig_handoff", "", f"{item.get('code')}: {item.get('message')}", "none"))

    visual = None
    if direction:
        from ...fidelity import score_concept_view

        frame = out_dir / "light_check" / "concept_lit.png"
        try:
            visual = score_concept_view(reference, frame)
            visual.update(frame=str(frame), modelSha256=file_digest(glb_path), imageSha256=file_digest(frame),
                          referenceSha256=file_digest(Path(reference)),
                          view="concept_perspective" if projection else "concept_ortho")
        except (OSError, ValueError, ArithmeticError) as exc:
            visual = {"score": None, "reason": str(exc)[:180]}
        ctx.log(f"qa: concept view={visual.get('score')} / 100")
    passed = (len(faults) == 0) and (len(not_run) == 0)
    qa_result: dict[str, Any] = {
        "passed": passed,
        "faults": faults,
        "notRun": not_run,
        "checks": checks_summary,
        **({"visual": visual} if visual else {}),
        **({"rigReport": rig_report} if rig_report is not None else {}),
        "round": qa_round,
    }
    ctx.log(f"qa: round={qa_round} passed={passed} faults={len(faults)} notRun={len(not_run)}")
    return {
        "qa": qa_result,
        **({"rigReport": rig_report} if rig_report is not None else {}),
        "history": [{
            "node": "qa",
            "round": qa_round,
            "passed": passed,
            "faultCount": len(faults),
            "notRunCount": len(not_run),
            **({"rigStatus": rig_report["status"]} if rig_report is not None else {}),
        }],
    }


def review_qa(state: Model3DState) -> InterruptRequest:
    qa_block = state.get("qa") or {}
    faults = list(qa_block.get("faults") or [])
    not_run = list(qa_block.get("notRun") or [])
    qa_round = int(state.get("qaRound") or 0)
    if qa_block.get("passed"):
        summary = tr("所有交付体检项均已通过。")
    else:
        summary = tr(
            "交付体检未通过：发现 {faults} 处问题，{not_run} 项未能运行（第 {round} 轮）。",
            faults=len(faults),
            not_run=len(not_run),
            round=qa_round + 1,
        )
    items = [
        {
            "id": f"fault_{i}",
            "label": _check_label_zh(str(f.get("check") or "qa")),
            "status": "error",
            "meta": dict(f),
        }
        for i, f in enumerate(faults)
    ]
    for i, nr in enumerate(not_run):
        items.append({
            "id": f"not_run_{i}",
            "label": _check_label_zh(str(nr.get("check") or "qa")),
            "status": "warning",
            "meta": dict(nr),
        })
    options: list[dict[str, Any]] = [
        {"action": "approve", "label": tr("继续打包"), "style": "primary"},
    ]
    if not qa_block.get("passed") and any(f.get("fix") == "retopo" for f in faults):
        options.append({"action": "revise", "label": tr("回到重拓扑修复"), "style": "secondary"})
    options.append({"action": "abort", "label": tr("停止"), "style": "danger"})
    return {
        "kind": "form_confirm",
        "title": tr("交付体检结果"),
        "summary": summary,
        "items": items,
        "assetId": (state.get("master") or {}).get("assetId"),
        "options": options,
        "data": {"qa": qa_block, "qaRound": qa_round},
    }


def _retry_global_mesh(state, faults):
    """Global remeshing cannot fix an authoring placement or a local recipe defect."""
    low = state.get("low") or {}
    pending = [f for f in faults if isinstance(f, dict) and f.get("fix") == "retopo"]
    if not pending or low.get("reworkRejected"):
        return False
    if low.get("method") != "analytic":
        return True
    if (state.get("interfaces") or {}).get("ok") is False:
        # Keep all QA failures, including per-level contacts, so a new
        # assembly can be derived without losing the previous low mesh.
        return False
    owners = (state.get("assembly") or {}).get("owners") or {}
    checked = low.get("sampleRepairs") or {}
    return any(
        f.get("check") != "topology" or owners.get(f.get("part")) not in checked
        for f in pending
    )


def judge_qa(state: Model3DState) -> ResumeDecision:
    """Pure autopilot judge for `qa`: loop back to `retopo` at most 2 times, else continue with `passed=False` and doubts."""
    qa_block = state.get("qa") or {}
    if qa_block.get("passed") is True:
        return {"action": "approve"}

    qa_round = int(state.get("qaRound") or 0)
    faults = list(qa_block.get("faults") or [])
    has_retopo_fix = _retry_global_mesh(state, faults)

    low = state.get("low") or {}
    if low.get("rejected"):
        attempts = low.get("attempts") or []
        if any(a.get("timedOut") or a.get("solverFailed") for a in attempts):
            has_retopo_fix = False
        elif has_retopo_fix and low.get("triangles") and attempts:
            budget = _effective_budget(state)
            target, sharp, _, _ = _plan_retopo_params(low, budget, qa_round + 1, faults)
            target = min(target, max(deliver._QUAD_RETOPO_MIN_FACES, int(budget["maxTriangles"]) // 2))
            if sharp == low.get("preserveSharp", True) and any(a.get("targetFaces") == target for a in attempts):
                has_retopo_fix = False

    if qa_round < MAX_QA_REWORK and has_retopo_fix:
        reasons = "; ".join(f"{f.get('check')}: {f.get('what')}" for f in faults if f.get("fix") == "retopo")
        return {"action": "revise", "note": reasons}

    doubts = _fault_doubts(qa_block, tried=qa_round)
    note = "；".join(str(d.get("what") or "") for d in doubts)
    return {
        "action": "approve",
        "note": note,
        "formValues": {"passed": False, "doubts": doubts},
    }


def apply_qa(state: Model3DState, decision: ResumeDecision) -> dict[str, Any]:
    """Apply `qa` gate decision: increment `qaRound` on revise, or emit doubts and set `passed` on approve."""
    qa_round = int(state.get("qaRound") or 0)
    qa_block = state.get("qa") or {}
    action = str(decision.get("action") or "approve")

    if action == "revise":
        return {
            "qaRound": qa_round + 1,
            "history": [{"node": "qa", "decision": "revise", "round": qa_round}],
        }

    qa_passed = bool(qa_block.get("passed"))
    if not qa_passed:
        raw_doubts = (decision.get("formValues") or {}).get("doubts")
        doubts: list[Doubt] = list(raw_doubts) if isinstance(raw_doubts, list) and raw_doubts else _fault_doubts(
            qa_block, tried=qa_round
        )
        try:
            ctx = gates.context()
        except RuntimeError:
            ctx = None
        if ctx is not None:
            for item in doubts:
                ctx.doubt(item)
        return {
            "passed": False,
            "history": [{"node": "qa", "decision": "approve", "round": qa_round, "passed": False}],
        }

    overall_passed = False if state.get("passed") is False else True
    return {
        "passed": overall_passed,
        "history": [{"node": "qa", "decision": "approve", "round": qa_round, "passed": overall_passed}],
    }


def route_qa(state: Model3DState) -> str | None:
    """Pure router for `qa`: return `'retopo'` after a revise decision, otherwise `'pack'`."""
    for entry in reversed(state.get("history") or []):
        if entry.get("node") == "qa" and "decision" in entry:
            return "retopo" if entry["decision"] == "revise" else None
    return None


# ---------------------------------------------------------------------------
# Node 8: pack — per-engine packages, joints, packed textures, and material notes
# ---------------------------------------------------------------------------

@master_source.preserved
@lod_checkpoint.verified
def pack(state: Model3DState) -> dict[str, Any]:
    """Package LODs, colliders, joints, engine-packed textures, and material notes per requested engine."""
    ctx = gates.context()
    ctx.check_cancelled()
    lod0_path = _latest_model_path(state, prefer=("lods", "baked", "low", "repaired", "master"))
    if lod0_path is None:
        raise Problem(422, tr("缺少可打包的交付模型文件"))

    raw_engines = [str(e).strip().lower() for e in (state.get("engines") or ["generic"]) if str(e).strip()]
    engines = list(dict.fromkeys(e for e in raw_engines if e in _VALID_PACK_ENGINES)) or ["generic"]
    safe_base = _safe_name(state.get("name"), "Asset")
    budget = _effective_budget(state)
    out_dir = ctx.new_dir()

    # Stage canonical model folder (`lod0..lod2.glb`, `colliders.json`, optional `joints.json`) for bundling.
    model_dir = out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    lods_state = state.get("lods") or {}
    lod_src_paths = _complete_lod_paths(lods_state)
    if not lod_src_paths:
        raise Problem(422, tr("交付必须包含完整的 LOD0、LOD1、LOD2，请重新生成缺失的层级"),
                      code="INCOMPLETE_LOD_CHAIN")
    staged_lods: list[Path] = []
    staged_hashes = []
    levels = lods_state.get("levels") or []
    for lvl, src in enumerate(lod_src_paths):
        dst = model_dir / f"lod{lvl}.glb"
        expected = levels[lvl].get("sha256") if levels else None
        staged_hashes.append(lod_checkpoint.copy_level(src, dst, expected))
        staged_lods.append(dst)
    qa_record = state.get("qa") or {}
    lod_checkpoint.confirm_inspection(qa_record, staged_hashes)

    # Colliders
    col_state = state.get("colliders") or {}
    col_dst = model_dir / "colliders.json"
    # Use precisely the list that QA inspected, even after a disk interruption.
    if col_state.get("colliders") is None and col_state.get("path") and Path(str(col_state["path"])).is_file():
        shutil.copyfile(Path(str(col_state["path"])), col_dst)
    else:
        col_dst.write_text(
            json.dumps({"colliders": list(col_state.get("colliders") or []),
                        **({"fallback": True} if col_state.get("fallback") else {})},
                       ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

    if (state.get("low") or {}).get("method") == "analytic":
        physical = json.loads(col_dst.read_bytes())
        inventory = game_bundle.bind_render_nodes(staged_lods, physical)
        col_dst.write_text(json.dumps(inventory, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    # Joints via `joints.package`
    raw_joints = _collect_declared_joints(state, ctx.store)
    shipped_joints: list[dict[str, Any]] = []
    checked_joint_records: list[dict[str, Any]] = []
    joints_dst: Path | None = None
    joint_warnings: list[str] = []
    if raw_joints:
        valid_names = joints_mod.part_names(staged_lods[0])
        filtered_joints = {k: v for k, v in raw_joints.items() if k in valid_names}
        if filtered_joints:
            declared = joints_mod.declare(filtered_joints, valid_names)
            if _internal_joint_mesh(state, staged_lods[0]):
                joint_report=delivery_checks.joints(ctx,staged_lods[0],filtered_joints)
                j_block=joint_report["metrics"]["rawBlock"]
            else:
                j_block = joints_mod.check(staged_lods[0], declared)
            checked_joint_records = list(j_block.get("joints") or [])
            shipped_joints = joints_mod.package(checked_joint_records)
            joints_dst = model_dir / "joints.json"
            joints_dst.write_text(
                json.dumps({
                    "version": 1,
                    "space": "glTF world, +Y up, right-handed, metres. Angles in degrees, right-hand rule about axis.",
                    "joints": shipped_joints,
                }, ensure_ascii=False, allow_nan=False, indent=2),
                encoding="utf-8",
            )
            if unverified := [r["name"] for r in shipped_joints if r.get("verified") is False]:
                joint_warnings.append(
                    tr("关节 {joints} 未能完成运动检查，已按声明范围打包并标为未验证。", joints=", ".join(unverified))
                )
            if narrowed := [r["name"] for r in shipped_joints if "declaredRange" in r]:
                joint_warnings.append(
                    tr("关节 {joints} 已按无碰撞范围打包，声明范围保留在 declaredRange。", joints=", ".join(narrowed))
                )

    lod0_sha = staged_hashes[0]
    fbx_files = {}
    for eng in engines:
        (out_dir / eng).mkdir(parents=True, exist_ok=True)
        fbx_files[eng] = fbx_artifact.stage(ctx, qa_record, eng, lod0_sha, out_dir / eng)

    # Engine-packed textures + material notes
    stats = _measure_glb_mesh_stats(staged_lods[0])
    longest_m = stats["longest"] or float(state.get("targetLength") or 1.0)
    tex_size = deliver.compute_texture_size(longest_m, budget["texelDensity"], budget["texMax"])
    with tempfile.TemporaryDirectory(dir=out_dir, prefix="tex-") as scratch:
        raw_tex_info, features = _extract_glb_textures_for_pack(staged_lods[0], Path(scratch))
        if len(raw_tex_info.get("sets") or []) > 1:
            tex_size = min(tex_size, max(row["sourceResolution"] for row in raw_tex_info["sets"]))
        packed_textures = deliver.pack_engine_textures(raw_tex_info, tex_size, out_dir, engines)
    from . import game_surface
    source_maps=game_surface.package(state,out_dir)

    per_engine_files: dict[str, dict[str, Any]] = {}
    material_notes: dict[str, str] = {}
    engine_caps: dict[str, Any] = {}

    material_mapping = game_bundle.engine_material_mapping(staged_lods[0])
    for eng in engines:
        eng_dir = out_dir / eng
        eng_dir.mkdir(parents=True, exist_ok=True)
        eng_col = eng_dir / "colliders.json"
        _link_or_copy(col_dst, eng_col)
        eng_joints: str | None = None
        if joints_dst is not None:
            j_copy = eng_dir / "joints.json"
            _link_or_copy(joints_dst, j_copy)
            eng_joints = str(j_copy)

        fbx = fbx_files[eng]
        note = _material_note_for_engine(eng, features)
        if fbx:
            note += "\n" + game_bundle.FBX_GUIDE
        if source_maps:
            bindings=set(((state.get("baked") or {}).get("baseColorUV") or {}).values())
            channel=("per prototype, see baseColorUV" if len(bindings)>1 else
                     "TEXCOORD_1" if bindings=={1} else "TEXCOORD_0")
            note += f"\nBase color · {channel}. Normal, AO, roughness and metallic · TEXCOORD_1. LOD0 source maps · ../bakes/index.json"
        material_notes[eng] = note
        note_path = eng_dir / "material_note.txt"
        note_path.write_text(note + "\n", encoding="utf-8")
        if eng in deliver.ENGINE_MATERIAL_CAPABILITIES:
            engine_caps[eng] = deliver.ENGINE_MATERIAL_CAPABILITIES[eng]

        bundle_path: str | None = None
        if eng == "godot":
            zip_out = eng_dir / f"{safe_base}_godot.zip"
            game_bundle.bundle_project(model_dir, zip_out)
            bundle_path = str(zip_out)
        elif eng in ("unity", "unreal"):
            zip_out = eng_dir / f"{safe_base}_{eng}.zip"
            extra = {"fbx": Path(fbx["fbx"]), "fbx_engine": eng, "fbx_sha256": fbx["fbxSha256"]} if fbx else {}
            if game_bundle.bundle_engines(model_dir, zip_out, **extra):
                bundle_path = str(zip_out)

        # Engine archives are self-contained. Their identical loose GLBs can
        # share the package's checked model directory. Never alias the input
        # checkpoint or its separate recovery copy. A loose export still needs
        # all three files in its own folder when there is no bundle.
        if bundle_path:
            eng_lods = [str(p) for p in staged_lods]
        else:
            eng_lods = []
            for lvl, src in enumerate(staged_lods):
                dst = eng_dir / f"lod{lvl}.glb"
                lod_checkpoint.copy_level(src, dst, staged_hashes[lvl])
                eng_lods.append(str(dst))
        per_engine_files[eng] = {
            "dir": str(eng_dir),
            "lods": eng_lods,
            "lod0": eng_lods[0],
            **fbx,
            "colliders": str(eng_col),
            "joints": eng_joints,
            "bundle": bundle_path,
            "textures": packed_textures.get(eng) or {},
            "materialNote": note,
            "materialNotePath": str(note_path),
        }

    # Persist delivered LOD0 GLB into the asset library (idempotent via ctx.once) so `engine` can publish it.
    master_id = (state.get("master") or {}).get("assetId")
    parent_id: str | None = None
    if master_id and master_id != f"glb-{lod0_sha}":
        try:
            ctx.store.asset(str(master_id))
            parent_id = str(master_id)
        except Problem:
            parent_id = None

    spec = delivery_spec(state)

    def _import_delivered() -> dict[str, Any]:
        from ...store import MAX_GLB_BYTES
        # The relaxed limit is confined to verified, local analytic builds.
        trusted=((state.get("low") or {}).get("method")=="analytic"
                 and (state.get("baked") or {}).get("sha256")==lod0_sha
                 and staged_lods[0].stat().st_size>MAX_GLB_BYTES)
        rec = ctx.store.import_path(
            staged_lods[0],
            source="local",
            parent_id=parent_id,
            operation={
                "kind": "deliver_package",
                "deliverySpec": spec,
                "masterId":master_id,
                "masterVersion":(state.get("master") or {}).get("recipeSha256"),
                **({"workflowIntermediate": True} if state.get("passed") is False else {}),
                "version": 2,
                "runId": ctx.run_id,
                "engines": engines,
                "dir": str(out_dir),
            },
            name=f"{safe_base}.glb",
            category=_store_category(state),
            tags=["deliver", *engines, *(["character"] if str(state.get("assetType") or "") == "organic_character" else [])],
            **({"_authoring":True} if trusted else {}),
        )
        return {"assetId": rec["id"], "sha256": rec["sha256"]}

    pack_once_key = f"pack:{lod0_sha}:{'_'.join(engines)}"
    if state.get("passed") is False:
        # A later accepted run may produce the same LOD0 after fixes to
        # colliders, texture sidecars or checks. It must still promote it.
        pack_once_key += ":intermediate"
    try:
        delivered = ctx.once(pack_once_key, _import_delivered)
    except gates.Unsure:
        expected_id = f"glb-{lod0_sha}"
        try:
            existing = ctx.store.asset(expected_id)
            if existing.get("workflowIntermediate") and state.get("passed") is not False:
                delivered = _import_delivered()
            else:
                delivered = {"assetId": existing["id"], "sha256": existing["sha256"]}
        except Problem:
            delivered = _import_delivered()
        records = getattr(ctx, "records", None)
        if records is not None:
            records.once_done(ctx.run_id, pack_once_key, delivered)
    # Joints can change while the mesh, and so the remembered import, stays the same.
    joints_key = f"pack-joints:{delivered['assetId']}"
    if checked_joint_records:
        ctx.store.set_joints(delivered["assetId"], checked_joint_records)
        ctx.mark(joints_key)
    elif ctx.marked(joints_key):
        ctx.store.set_joints(delivered["assetId"], [])

    rig_report = state.get("rigReport") or (state.get("qa") or {}).get("rigReport")
    manifest_path = out_dir / "delivery_manifest.json"
    manifest_payload = {
        "schemaVersion": 1,
        "assetId": delivered["assetId"],
        "assetType": asset_type_of(state),
        "deliverySpec": spec,
        "master": {k:(state.get("master") or {}).get(k) for k in (
            "assetId","sha256","engineeringSha256","exchangeSha256","recipeSha256"
        )},
        "engines": engines,
        "passed": state.get("passed"),
        "qa": {k: (state.get("qa") or {}).get(k) for k in ("passed", "faults", "notRun")},
        **({"rigReport": rig_report} if rig_report is not None else {}),
        **({"visual": {k: v for k, v in state["qa"]["visual"].items() if k != "frame"}}
           if (state.get("qa") or {}).get("visual", {}).get("modelSha256") == lod0_sha else {}),
        "textureSize": tex_size,
        "sourceMaps":source_maps,
        "masterSha256":(state.get("master") or {}).get("sha256"),
        "materialNotes": material_notes,
        "materialMapping": material_mapping,
        "engineCapabilities": engine_caps,
        "joints": shipped_joints,
        "warnings": joint_warnings,
        "files": per_engine_files,
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    ctx.log(f"pack: packaged engines={engines} joints={len(shipped_joints)} assetId={delivered['assetId']}")
    return {
        "package": {
            "deliverySpec": spec,
            "assetType": asset_type_of(state),
            "dir": str(out_dir),
            "manifestPath": str(manifest_path),
            "assetId": delivered["assetId"],
            "sha256": delivered["sha256"],
            "engines": engines,
            "files": per_engine_files,
            "materialNotes": material_notes,
            "materialMapping": material_mapping,
            "engineCapabilities": engine_caps,
            "joints": shipped_joints,
            "jointsPath": str(joints_dst) if joints_dst is not None else None,
            "textures": packed_textures,
            "textureSize": tex_size,
            "detectedFeatures": features,
            **({"rigReport": rig_report} if rig_report is not None else {}),
            "warnings": joint_warnings,
        },
        "history": [{"node": "pack", "engines": engines, "joints": len(shipped_joints)}],
    }


def review_pack(state: Model3DState) -> InterruptRequest:
    pkg = state.get("package") or {}
    engines = "、".join(pkg.get("engines") or []) or "-"
    return {
        "kind": "form_confirm",
        "title": tr("引擎打包结果"),
        "summary": tr("已完成目标引擎打包（{engines}）。", engines=engines),
        "items": [],
        "assetId": pkg.get("assetId") or (state.get("master") or {}).get("assetId"),
        "options": [
            {"action": "approve", "label": tr("继续"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"package": pkg},
    }


# ---------------------------------------------------------------------------
# Node 9: engine — verify import into a throw-away copy of user's project
# ---------------------------------------------------------------------------

def _infer_engine_from_project(project_path: Path) -> str | None:
    if project_path.is_file() and project_path.suffix.lower() == ".uproject":
        return "unreal"
    if project_path.is_dir():
        if (project_path / "project.godot").is_file():
            return "godot"
        if (project_path / "ProjectSettings" / "ProjectVersion.txt").is_file():
            return "unity"
        if any(project_path.glob("*.uproject")):
            return "unreal"
    return None


MAX_PROJECT_COPY_BYTES = 2 * 1024**3


def _project_copy_bytes(user_project: Path, limit: int = MAX_PROJECT_COPY_BYTES) -> int:
    """Bytes the throw-away copy would take; stops counting once past `limit`."""
    root = user_project.parent if user_project.is_file() else user_project
    total = 0
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in _PROJECT_COPY_IGNORE]
        for name in files:
            try:
                total += (Path(folder) / name).lstat().st_size
            except OSError:
                continue
            if total > limit:
                return total
    return total


def _copy_project_throwaway(user_project: Path, copy_dir: Path) -> Path:
    """Copy the user's project into a throw-away folder inside `ctx.new_dir()`. Never touch `user_project`."""
    is_uproject = user_project.is_file() and user_project.suffix.lower() == ".uproject"
    src_root = (user_project.parent if is_uproject else user_project).resolve()
    dst_resolved = copy_dir.resolve()

    def _ignore(cur_dir: str, names: list[str]) -> set[str]:
        ignored = {n for n in names if n in _PROJECT_COPY_IGNORE}
        cur_p = Path(cur_dir).resolve()
        for n in names:
            cand = (cur_p / n).resolve()
            if cand == dst_resolved or cand in dst_resolved.parents:
                ignored.add(n)
        return ignored

    shutil.copytree(
        src_root,
        copy_dir,
        ignore=_ignore,
        symlinks=True,
        dirs_exist_ok=False,
    )
    return (copy_dir / user_project.name) if is_uproject else copy_dir


def _verify_import_receipt(engine: str, asset_id: str, root: Path, receipt: dict[str, Any]) -> None:
    """Only attest the LOD0 native import that publish actually performs."""
    if (receipt.get("status") != "succeeded" or receipt.get("target") != engine
            or receipt.get("assetId") != asset_id):
        raise ValueError(tr("编辑器回执与当前引擎或资产不符"))
    if engine == "unreal" and (receipt.get("mode") != "ue5_import" or not receipt.get("assets")):
        raise ValueError(tr("仅生成了 Unreal 交换包，未收到原生资产导入回执"))
    if engine == "unity" and not receipt.get("guid"):
        raise ValueError(tr("Unity 未返回 Prefab 的 GUID"))
    if engine in ("godot", "blender") and int(receipt.get("meshes") or 0) <= 0:
        raise ValueError(tr("编辑器未确认导入任何网格"))
    native = Path(receipt.get("path") or "").resolve()
    suffix = {"unreal": ".json", "godot": ".tscn", "unity": ".prefab", "blender": ".blend"}[engine]
    if (not native.is_relative_to(root.resolve()) or native.suffix.lower() != suffix
            or not native.is_file() or not native.stat().st_size
            or (receipt.get("files") or {}).get(str(native)) != file_digest(native)):
        raise ValueError(tr("原生导入文件缺失、路径异常或与回执不一致"))


@master_source.preserved
def engine(state: Model3DState) -> dict[str, Any]:
    """Import into a throw-away copy of `projectPath` via `publish` when editor is installed; never fails the run."""
    ctx = gates.context()
    ctx.check_cancelled()

    if state.get("passed") is False or (state.get("qa") or {}).get("passed") is False:
        return {
            "engine": {"verified": False, "reason": tr("模型未达标，未送交编辑器验证"), "screenshots": [], "results": {}},
            "history": [{"node": "engine", "verified": False}],
        }
    raw_project = str(state.get("projectPath") or "").strip()
    if not raw_project:
        reason = tr("未配置目标引擎工程路径，未执行引擎内验证")
        ctx.log("engine: skipped (projectPath not set)")
        return {
            "engine": {"verified": False, "reason": reason, "screenshots": [], "results": {}},
            "history": [{"node": "engine", "verified": False}],
        }

    user_project = Path(raw_project).resolve()
    if not user_project.exists():
        reason = tr("目标引擎工程路径不存在，未执行引擎内验证")
        ctx.log(f"engine: skipped (projectPath does not exist: {user_project})")
        return {
            "engine": {"verified": False, "reason": reason, "screenshots": [], "results": {}},
            "history": [{"node": "engine", "verified": False}],
        }

    raw_engines = [str(e).strip().lower() for e in (state.get("engines") or []) if str(e).strip()]
    targets = list(dict.fromkeys(e for e in raw_engines if e in _PUBLISH_ENGINES))
    inferred = _infer_engine_from_project(user_project)
    if inferred and not targets:
        targets = [inferred]
    if not targets:
        reason = tr("目标引擎列表中没有可本地验证的编辑器（需指定 unity、unreal、godot 或 blender）")
        ctx.log("engine: skipped (no verifiable target engine)")
        return {
            "engine": {"verified": False, "reason": reason, "screenshots": [], "results": {}},
            "history": [{"node": "engine", "verified": False}],
        }

    # Probe installed editors through `publish.editor_path`.
    installed: list[tuple[str, str]] = []
    missing_reasons: dict[str, str] = {}
    for eng in targets:
        if inferred and eng != inferred:
            missing_reasons[eng] = tr("当前工程为 {engine}，未执行此目标的导入验证", engine=inferred)
            continue
        try:
            exe = publish_mod.editor_path(eng, store=ctx.store)
            if exe and str(exe).strip():
                installed.append((eng, str(exe)))
            else:
                missing_reasons[eng] = tr("未检测到 {engine} 编辑器", engine=eng)
        except Exception as exc:
            missing_reasons[eng] = str(exc)[:200]

    if not installed:
        reason = tr("未执行引擎内验证：{detail}", detail="；".join(missing_reasons.values()))
        ctx.log(f"engine: skipped (editors not installed: {missing_reasons})")
        return {
            "engine": {
                "verified": False,
                "reason": reason,
                "screenshots": [],
                "results": {e: {"verified": False, "reason": r} for e, r in missing_reasons.items()},
            },
            "history": [{"node": "engine", "verified": False}],
        }

    pkg = state.get("package") or {}
    asset_id = pkg.get("assetId")
    if not asset_id:
        return {
            "engine": {"verified": False, "reason": tr("缺少已打包的 LOD0 资产"), "screenshots": [], "results": {}},
            "history": [{"node": "engine", "verified": False}],
        }

    if _project_copy_bytes(user_project) > MAX_PROJECT_COPY_BYTES:
        reason = tr("目标工程超过 {size} GB，为免占满硬盘未复制验证，请在引擎中手动导入检查", size=MAX_PROJECT_COPY_BYTES // 1024**3)
        ctx.log("engine: skipped (project too large to copy)")
        return {
            "engine": {"verified": False, "reason": reason, "screenshots": [], "results": {}},
            "history": [{"node": "engine", "verified": False}],
        }

    out_dir = ctx.new_dir()
    results: dict[str, dict[str, Any]] = {
        e: {"verified": False, "reason": r} for e, r in missing_reasons.items()
    }
    screenshots: list[str] = []

    for eng, exe in installed:
        ctx.check_cancelled()
        copy_dir = out_dir / f"throwaway_{eng}"
        try:
            if pkg.get("files"):
                entry = pkg["files"].get(eng) or pkg["files"].get("generic") or {}
                lod0 = Path(entry.get("lod0") or "")
                if not lod0.is_file() or file_digest(lod0) != pkg.get("sha256"):
                    raise ValueError(tr("交付包的 LOD0 文件缺失或已发生变更"))
            copy_target = _copy_project_throwaway(user_project, copy_dir)
            receipt = publish_mod.publish(
                ctx.store,
                str(asset_id),
                eng,  # type: ignore[arg-type]
                project_path=str(copy_target),
                open_engine=False,
            )
            _verify_import_receipt(eng, str(asset_id), copy_dir, receipt)
            if pkg.get("sha256") and receipt.get("sha256") != pkg["sha256"]:
                raise ValueError(tr("引擎回执的模型与打包的 LOD0 不一致"))
            shots = [str(s) for s in (receipt.get("screenshots") or []) if s]
            if receipt.get("screenshot"):
                shots.append(str(receipt["screenshot"]))
            # Keep the pictures; the copied project itself is removed below.
            eng_shots = []
            for i, shot in enumerate(shots):
                if Path(shot).is_file():
                    kept = out_dir / f"{eng}_{i}{Path(shot).suffix or '.png'}"
                    shutil.copyfile(shot, kept)
                    eng_shots.append(str(kept))
            screenshots.extend(eng_shots)
            results[eng] = {
                "verified": True,
                "scope": "lod0_import",
                "editorVersion": receipt.get("editorVersion"),
                "editor": exe,
                "screenshots": eng_shots,
            }
        except Exception as exc:
            logger.warning("engine verification failed for %s: %s", eng, exc)
            results[eng] = {
                "verified": False,
                "editor": exe,
                "reason": str(exc)[:300],
            }
        finally:
            # A copy of a game project can be gigabytes; never leave one per run in the data folder.
            shutil.rmtree(copy_dir, ignore_errors=True)

    all_ok = bool(results) and all(r.get("verified") is True for r in results.values())
    failed_engines = [e for e, r in results.items() if not r.get("verified")]
    if all_ok:
        reason = ""
    else:
        detail = "；".join(f"{e}: {results[e].get('reason', '')}" for e in failed_engines)
        reason = tr("引擎内导入验证未全部通过：{detail}", detail=detail)
        # Only raise a doubt when an installed editor actually failed an import attempt.
        if any(e not in missing_reasons for e in failed_engines):
            ctx.doubt({
                "what": tr("目标引擎导入验证失败（{detail}），交付包已保留，请在引擎中手动导入检查", detail=detail),
                "nodeId": "engine",
            })

    ctx.log(f"engine: verified={all_ok} targets={targets}")
    return {
        "engine": {
            "verified": all_ok,
            "scope": "lod0_import",
            "packageVerified": False,
            "reason": reason,
            "screenshots": screenshots,
            "results": results,
        },
        "history": [{"node": "engine", "verified": all_ok}],
    }


def review_engine(state: Model3DState) -> InterruptRequest:
    eng = state.get("engine") or {}
    summary = (
        tr("LOD0 模型已通过目标引擎导入验证，整包场景、LOD 切换与碰撞尚未验证。")
        if eng.get("verified")
        else str(eng.get("reason") or tr("未完成引擎内验证。"))
    )
    return {
        "kind": "form_confirm",
        "title": tr("引擎内验证结果"),
        "summary": summary,
        "items": [],
        "assetId": (state.get("package") or {}).get("assetId") or (state.get("master") or {}).get("assetId"),
        "options": [
            {"action": "approve", "label": tr("完成"), "style": "primary"},
            {"action": "abort", "label": tr("停止"), "style": "danger"},
        ],
        "data": {"engine": eng},
    }
