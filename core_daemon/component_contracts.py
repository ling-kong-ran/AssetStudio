"""Per-component contracts, repeated-instance collapsing, and complexity evaluation.

Produced by the planning step before any isolated component run starts. Each component
receives only its own contract (`contracts/<component_id>.json`) and its own reference
sheet (`sheet.png`), never any other component's work or files.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .i18n import tr
from .store import Problem

CONTRACT_SCHEMA_VERSION = 1

DEFAULT_COMPLEXITY_THRESHOLDS: dict[str, Any] = {
    "minDistinctComponents": 4,
    "triggerOnRepeatedComponent": True,
    "maxSingleContextDetailLoad": 12,
    "detailWeightPerComponent": 1,
    "detailWeightPerDetail": 1,
    "detailWeightPerInterface": 1,
    "detailWeightPerJoint": 2,
    "defaultConcurrency": 3,
    "maxConcurrency": 8,
}

_VALID_JOINT_TYPES = ("hinge", "spin", "slide", "fixed")
_VALID_MATING_SHAPES = (
    "flat_seam",
    "flange",
    "socket",
    "cylindrical_pin",
    "mortise",
    "butt_joint",
    "collar",
    "rail_slot",
    "custom",
)


def _budgets_file() -> Path:
    return Path(__file__).resolve().parent / "data" / "game_budgets.json"


def load_parallel_thresholds(budgets: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read parallel complexity thresholds from `game_budgets.json` (data, not code)."""
    if budgets is None:
        p = _budgets_file()
        budgets = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    raw = budgets.get("componentParallel") if isinstance(budgets, dict) else None
    merged = dict(DEFAULT_COMPLEXITY_THRESHOLDS)
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in merged and v is not None:
                merged[k] = v
    return merged


def _vec3(val: Any, field: str, *, positive: bool = False) -> list[float]:
    if (
        not isinstance(val, (list, tuple))
        or len(val) != 3
        or any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in val)
    ):
        raise Problem(422, tr("{field} 需要 3 个有限数值", field=field))
    out = [round(float(x), 6) for x in val]
    if positive and min(out) <= 0:
        raise Problem(422, tr("{field} 各轴尺寸必须大于 0", field=field))
    return out


def _require_unit_vec3(val: Any, field: str) -> list[float]:
    if (
        not isinstance(val, (list, tuple))
        or len(val) != 3
        or any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in val)
    ):
        raise Problem(422, tr("{field} 需要 3 个有限数值", field=field))
    arr = np.asarray([float(x) for x in val], dtype=float)
    n = float(np.linalg.norm(arr))
    if n < 1e-9:
        raise Problem(422, tr("{field} 不能为零向量", field=field))
    return [round(float(x), 6) for x in (arr / n)]


def _normalize_joint(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or not raw:
        return None
    jtype = str(raw.get("type") or "").strip().lower()
    if jtype not in _VALID_JOINT_TYPES:
        raise Problem(422, tr("关节类型必须为 hinge、spin、slide 或 fixed"))
    out: dict[str, Any] = {"type": jtype}
    if raw.get("parent") is not None:
        out["parent"] = str(raw["parent"]).strip()
    if jtype == "fixed":
        return out
    axis = raw.get("axis")
    if isinstance(axis, str) and axis.upper() in ("X", "Y", "Z"):
        out["axis"] = axis.upper()
    elif isinstance(axis, (list, tuple)) and len(axis) == 3:
        out["axis"] = _require_unit_vec3(axis, "joint.axis")
    else:
        raise Problem(422, tr("活动关节需要提供 axis（X/Y/Z 或三维向量）"))
    if jtype == "spin":
        # A free turn has no limit. A range on a spin is invalid in joints.declare.
        if raw.get("range") not in (None, [0, 360], (0, 360)):
            raise Problem(422, "A limited turn must be a hinge, not a spin")
    else:
        rng = raw.get("range")
        if (
            not isinstance(rng, (list, tuple))
            or len(rng) != 2
            or any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in rng)
            or float(rng[0]) > 0
            or float(rng[1]) < 0
            or float(rng[0]) >= float(rng[1])
        ):
            raise Problem(422, tr("关节 range 需为 [low, high] 且满足 low <= 0 <= high、low < high"))
        out["range"] = [round(float(rng[0]), 4), round(float(rng[1]), 4)]
    if raw.get("origin") is not None and jtype != "slide":
        out["origin"] = _vec3(raw["origin"], "joint.origin")
    return out


def _normalize_interface(raw: dict[str, Any], default_tol: float) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise Problem(422, tr("接口定义必须为对象"))
    neighbour = str(raw.get("neighbourId") or "").strip()
    if not neighbour:
        raise Problem(422, tr("接口缺少邻接组件 neighbour_id"))
    attach_raw = raw.get("attachPointYUp")
    if attach_raw is None:
        raise Problem(422, tr("接口缺少连接点 attach_point_y_up"))
    attach_pt = _vec3(attach_raw, "attachPointYUp")
    normal_raw = raw.get("attachNormalYUp")
    if normal_raw is None:
        raise Problem(422, tr("接口缺少连接法线 attach_normal_y_up"))
    attach_normal = _require_unit_vec3(normal_raw, "attachNormalYUp")
    shape_raw = raw.get("matingShape")
    shape = str(shape_raw or "").strip().lower()
    if not shape or shape not in _VALID_MATING_SHAPES:
        raise Problem(
            422,
            tr(
                "接口配合形状 mating_shape 无效：{shape}（可选：{allowed}）",
                shape=shape or "",
                allowed=", ".join(sorted(_VALID_MATING_SHAPES)),
            ),
        )
    mating_raw = raw.get("matingSizeM")
    if (
        not isinstance(mating_raw, (list, tuple))
        or len(mating_raw) not in (2, 3)
        or any(type(v) not in (int, float) or not math.isfinite(float(v)) or float(v) <= 0 for v in mating_raw)
    ):
        raise Problem(422, tr("接口配合尺寸 mating_size_m 需要 2 或 3 个大于 0 的有限数值"))
    mating_size = [round(float(v), 5) for v in mating_raw]
    tol_raw = raw.get("clearanceToleranceM")
    tol = round(max(0.0005, float(tol_raw)), 5) if isinstance(tol_raw, (int, float)) else round(default_tol, 5)
    entry: dict[str, Any] = {
        "neighbourId": neighbour,
        "attachPointYUp": attach_pt,
        "attachNormalYUp": attach_normal,
        "matingShape": shape,
        "matingSizeM": mating_size,
        "clearanceToleranceM": tol,
        "source": str(raw.get("source") or "declared"),
    }
    if raw.get("notes"):
        entry["notes"] = str(raw["notes"]).strip()[:240]
    joint = _normalize_joint(raw.get("joint"))
    if joint is not None:
        entry["joint"] = joint
    return entry


def _normalize_placement(raw: dict[str, Any], default_id: str, donor_bounds: dict[str, Any]) -> dict[str, Any]:
    pid = str(raw.get("id") or default_id).strip()
    center = _vec3(raw.get("centerYUp") or donor_bounds["centerYUp"], "centerYUp")
    size = _vec3(raw.get("sizeYUp") or donor_bounds["sizeYUp"], "sizeYUp", positive=True)
    pivot_raw = raw.get("pivotYUp")
    pivot = _vec3(pivot_raw, "pivotYUp") if pivot_raw is not None else list(center)
    rot_raw = raw.get("rotationYDeg", 0.0)
    rot = round(float(rot_raw or 0.0), 3)
    mirror_raw = raw.get("mirrorX", False)
    return {
        "id": pid,
        "centerYUp": center,
        "sizeYUp": size,
        "pivotYUp": pivot,
        "rotationYDeg": rot,
        **{key:float(raw[key]) for key in ("rotationXDeg","rotationZDeg") if raw.get(key)},
        "mirrorX": bool(mirror_raw),
    }


def _spec_placement_to_camel(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return raw
    key_map = {
        "center_y_up": "centerYUp",
        "size_y_up": "sizeYUp",
        "pivot_y_up": "pivotYUp",
        "rotation_y_deg": "rotationYDeg",
        "rotation_x_deg": "rotationXDeg",
        "rotation_z_deg": "rotationZDeg",
        "mirror_x": "mirrorX",
    }
    return {key_map.get(k, k): v for k, v in raw.items()}


def _spec_interface_to_camel(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return raw
    key_map = {
        "neighbour_id": "neighbourId",
        "attach_point_y_up": "attachPointYUp",
        "attach_normal_y_up": "attachNormalYUp",
        "mating_shape": "matingShape",
        "mating_size_m": "matingSizeM",
        "clearance_tolerance_m": "clearanceToleranceM",
    }
    return {key_map.get(k, k): v for k, v in raw.items()}


def placement_box(pl):
    """World AABB of a local Y-up placement after rotation around its centre."""
    c = np.asarray(pl["centerYUp"], dtype=float)
    s = np.asarray(pl["sizeYUp"], dtype=float).copy()
    from .component_assembly import placement_rotation
    s=np.abs(placement_rotation(pl))@s
    return c, s, c - s / 2, c + s / 2


def _derive_neighbour_interfaces(
    unique_items: list[dict[str, Any]],
    target_length: float,
) -> dict[str, list[dict[str, Any]]]:
    """Derive contact/mating interfaces from adjacent component bounding boxes when not explicitly declared."""
    threshold = max(0.015, 0.05 * target_length)
    default_tol = max(0.002, 0.003 * target_length)
    derived: dict[str, list[dict[str, Any]]] = {u["id"]: [] for u in unique_items}
    item_boxes: list[tuple[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = []
    for u in unique_items:
        p_boxes = []
        for pl in u.get("placements") or []:
            p_boxes.append(placement_box(pl))
        if p_boxes:
            item_boxes.append((u["id"], p_boxes))

    for i in range(len(item_boxes)):
        id_a, boxes_a = item_boxes[i]
        for j in range(i + 1, len(item_boxes)):
            id_b, boxes_b = item_boxes[j]
            best: tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None
            for ba in boxes_a:
                _, _, lo_a, hi_a = ba
                for bb in boxes_b:
                    _, _, lo_b, hi_b = bb
                    sep_vec = np.maximum(0.0, np.maximum(lo_a - hi_b, lo_b - hi_a))
                    gap = float(np.linalg.norm(sep_vec))
                    if gap <= threshold and (best is None or gap < best[0]):
                        best = (gap, ba, bb)
            if best is None:
                continue
            _gap, (c_a, s_a, lo_a, hi_a), (c_b, s_b, lo_b, hi_b) = best
            # Estimate mating plane center and overlap footprint
            ov_lo = np.maximum(lo_a, lo_b)
            ov_hi = np.minimum(hi_a, hi_b)
            mid = np.where(ov_hi >= ov_lo, (ov_lo + ov_hi) / 2.0, (np.minimum(hi_a, hi_b) + np.maximum(lo_a, lo_b)) / 2.0)
            delta = c_b - c_a
            dominant = int(np.argmax(np.abs(delta))) if np.linalg.norm(delta) > 1e-6 else 1
            normal_ab = [0.0, 0.0, 0.0]
            normal_ab[dominant] = 1.0 if delta[dominant] >= 0 else -1.0
            normal_ba = [-v for v in normal_ab]
            other_axes = [ax for ax in (0, 1, 2) if ax != dominant]
            mating_size = [
                round(max(0.01, float(max(0.0, ov_hi[ax] - ov_lo[ax]) or min(s_a[ax], s_b[ax]) * 0.5)), 5)
                for ax in other_axes
            ]
            pt = [round(float(v), 6) for v in mid]
            derived[id_a].append({
                "neighbourId": id_b,
                "attachPointYUp": pt,
                "attachNormalYUp": normal_ab,
                "matingShape": "flat_seam",
                "matingSizeM": mating_size,
                "clearanceToleranceM": round(default_tol, 5),
                "source": "derived_bounds",
            })
            derived[id_b].append({
                "neighbourId": id_a,
                "attachPointYUp": pt,
                "attachNormalYUp": normal_ba,
                "matingShape": "flat_seam",
                "matingSizeM": mating_size,
                "clearanceToleranceM": round(default_tol, 5),
                "source": "derived_bounds",
            })
    return derived


def _allocate_budgets(
    unique_items: list[dict[str, Any]],
    *,
    overall_budget: int,
    platform: str,
    category: str,
    budgets_data: dict[str, Any],
) -> None:
    """Distribute overall triangle & texture budgets across unique components (accounting for repeats)."""
    cat_cfg = (budgets_data.get("categories") or {}).get(category) or {}
    tex_cap = int(((cat_cfg.get("texMax") or {}).get(platform)) or (2048 if platform == "pc" else 1024))
    # Instances cost triangles, but share their prototype's texture pixels.
    weights = []
    texture_areas = []
    for item in unique_items:
        sx, sy, sz = item["bounds"]["sizeYUp"]
        area = 2.0 * (sx * sy + sy * sz + sz * sx)
        detail_factor = 1.0 + 0.12 * len(item.get("details") or [])
        w = max(0.05, math.sqrt(max(area, 1e-4)) * detail_factor)
        weights.append(w)
        texture_areas.append(max(area, 1e-4) * detail_factor)

    total_texture_area = sum(texture_areas)

    total_weighted_instances = sum(w * max(1, len(u["placements"])) for w, u in zip(weights, unique_items))
    min_share = 300 if platform == "mobile" else 500
    for w, texture_area, item in zip(weights, texture_areas, unique_items):
        explicit_tris = item.pop("_explicitTriangleBudget", None)
        explicit_tex = item.pop("_explicitTextureBudgetPx", None)
        inst_count = max(1, len(item["placements"]))
        if isinstance(explicit_tris, int) and explicit_tris > 0:
            tri_share = explicit_tris
        else:
            per_inst = int(round(overall_budget * (w / max(total_weighted_instances, 1e-6))))
            tri_share = max(min_share, min(overall_budget, per_inst))
        if isinstance(explicit_tex, int) and 128 <= explicit_tex <= 4096:
            tex_px = explicit_tex
        else:
            frac = texture_area / max(total_texture_area, 1e-6)
            if platform == "mobile":
                tex_px = min(tex_cap, 1024 if frac >= 0.25 else 512)
            else:
                tex_px = min(tex_cap, 2048 if frac >= 0.30 else (1024 if frac >= 0.12 else 512))
        item["budget"] = {
            "triangleBudget": int(tri_share),
            "instanceCount": inst_count,
            "totalInstanceTriangles": int(tri_share * inst_count),
            "textureBudgetPx": int(tex_px),
            "platform": platform,
            "category": category,
            "overallTriangleBudget": int(overall_budget),
        }


def build_contracts_from_component_set(
    component_set: dict[str, Any],
    *,
    job_id: str,
    overall_budget: int | None = None,
    platform: str = "pc",
    category: str | None = None,
    budgets_data: dict[str, Any] | None = None,
    include_budget: bool = True,
) -> dict[str, Any]:
    """Derive isolated per-component contracts from a reviewed component set.

    Repeated components (declared via `placements`, `mirror_of`, or `instance_of`) are
    collapsed into a single unique component contract with a `placements` list so they
    are modelled ONCE and instanced at assembly.
    """
    if budgets_data is None:
        p = _budgets_file()
        budgets_data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    plat = "mobile" if str(platform or "").lower() == "mobile" else "pc"
    cats = budgets_data.get("categories") or {}
    cat = str(category or "").strip().lower()
    if include_budget:
        if not cat or cat not in cats:
            raise Problem(
                422,
                tr(
                    "组件契约缺少或不支持的资产类别：{category}（可选：{allowed}）",
                    category=category or "",
                    allowed=", ".join(cats.keys()),
                ),
            )
        cat_cfg = cats[cat]
        eff_budget: int | None = int(overall_budget if overall_budget is not None else cat_cfg[plat])
    else:
        if cat and cat not in cats:
            raise Problem(
                422,
                tr(
                    "组件契约缺少或不支持的资产类别：{category}（可选：{allowed}）",
                    category=category or "",
                    allowed=", ".join(cats.keys()),
                ),
            )
        eff_budget = int(overall_budget) if overall_budget is not None else None
    raw_len = component_set.get("targetLength")
    if type(raw_len) not in (int, float) or not math.isfinite(float(raw_len)) or float(raw_len) <= 0:
        raise Problem(422, tr("组件参考集缺少有效的目标长度 targetLength"))
    target_length = float(raw_len)
    default_tol = max(0.002, 0.003 * target_length)

    raw_rows = list(component_set.get("components") or [])
    specs_by_id = {s["id"]: s for s in (component_set.get("specs") or []) if isinstance(s, dict) and s.get("id")}
    if not raw_rows:
        raise Problem(422, tr("组件参考集为空，无法生成组件契约"))

    unique_map: dict[str, dict[str, Any]] = {}
    unique_order: list[str] = []

    # First pass: build unique master entries
    for row in raw_rows:
        donor_id = row.get("mirrorOf") or row.get("instanceOf")
        if donor_id:
            continue
        cid = str(row["id"])
        spec = specs_by_id.get(cid, {})
        center = _vec3(row.get("centerYUp") or spec.get("center_y_up") or [0.0, target_length * 0.25, 0.0], "center_y_up")
        size = _vec3(row.get("sizeYUp") or spec.get("size_y_up") or [target_length * 0.5] * 3, "size_y_up", positive=True)
        pivot_raw = row.get("pivotYUp") if "pivotYUp" in row else spec.get("pivot_y_up")
        pivot = _vec3(pivot_raw, "pivot_y_up") if pivot_raw is not None else list(center)
        rot_y = round(float(row.get("rotationYDeg") or spec.get("rotation_y_deg") or 0.0), 3)
        half = [s / 2.0 for s in size]
        bounds = {
            "centerYUp": center,
            "sizeYUp": size,
            "pivotYUp": pivot,
            "bboxMinYUp": [round(c - h, 6) for c, h in zip(center, half)],
            "bboxMaxYUp": [round(c + h, 6) for c, h in zip(center, half)],
        }
        raw_placements = (
            row["placements"]
            if row.get("placements")
            else ([_spec_placement_to_camel(pl) for pl in spec["placements"]] if isinstance(spec.get("placements"), list) else None)
        )
        placements: list[dict[str, Any]] = []
        if isinstance(raw_placements, list) and raw_placements:
            for idx, pl in enumerate(raw_placements):
                placements.append(_normalize_placement(pl, f"{cid}_{idx + 1}", bounds))
        else:
            placements.append({
                "id": cid,
                "centerYUp": list(center),
                "sizeYUp": list(size),
                "pivotYUp": list(pivot),
                "rotationYDeg": rot_y,
                "mirrorX": False,
            })

        raw_ifaces = (
            row["interfaces"]
            if row.get("interfaces")
            else ([_spec_interface_to_camel(inf) for inf in spec["interfaces"]] if isinstance(spec.get("interfaces"), list) else [])
        )
        interfaces = [_normalize_interface(inf, default_tol) for inf in raw_ifaces]
        gen = row.get("generation") or {}
        description = str(row.get("description") or gen.get("description") or spec.get("description") or "").strip()
        details = list(row.get("details") or spec.get("details") or [])
        material = row.get("material") if "material" in row else spec.get("material")
        palette = row.get("palette") if "palette" in row else spec.get("palette")

        contract: dict[str, Any] = {
            "schemaVersion": CONTRACT_SCHEMA_VERSION,
            "jobId": job_id,
            "componentSetId": component_set.get("id"),
            "id": cid,
            "label": str(row.get("label") or spec.get("label") or cid),
            "description": description,
            "details": details,
            "method": str(row.get("method") or spec.get("method") or "auto"),
            "sheetFile": "sheet.png",
            "sheetSha256": row.get("sheetSha256"),
            "sourceSheetPath": row.get("sheetPath"),
            "scale": {
                "units": "metres",
                "coordinateSystem": "glTF Y-up (+X right, +Y up, +Z front)",
                "overallTargetLengthM": round(target_length, 6),
            },
            "bounds": bounds,
            "placements": placements,
            "interfaces": interfaces,
            "material": material if material is not None else None,
            "palette": list(palette) if isinstance(palette, list) else [],
            "_explicitTriangleBudget": row.get("triangleBudget") or spec.get("triangle_budget"),
            "_explicitTextureBudgetPx": row.get("textureBudgetPx") or spec.get("texture_budget_px"),
        }
        embed_in = row.get("embedIn") or spec.get("embed_in")
        if embed_in:
            contract["embedIn"] = [str(v) for v in embed_in]
        if row.get("thin") or spec.get("thin"):
            contract["thin"] = True
        if spec.get("view_notes") or gen.get("viewNotes"):
            contract["viewNotes"] = dict(spec.get("view_notes") or gen.get("viewNotes") or {})
        if spec.get("radial_counts"):
            contract["radialCounts"] = dict(spec["radial_counts"])
        if row.get("landmarks") or spec.get("landmarks"):
            contract["landmarks"] = list(row.get("landmarks") or spec.get("landmarks") or [])
        unique_map[cid] = contract
        unique_order.append(cid)

    # Second pass: attach mirror_of / instance_of rows as placements on their donor component
    for row in raw_rows:
        donor_id = row.get("mirrorOf") or row.get("instanceOf")
        if not donor_id:
            continue
        donor = unique_map.get(str(donor_id))
        if donor is None:
            raise Problem(422, tr("重复实例 {id} 引用的源组件 {donor} 不存在", id=row.get("id"), donor=donor_id))
        spec = specs_by_id.get(str(row["id"]), {})
        is_mirror = bool(row.get("mirrorOf")) or bool(spec.get("mirror_x"))
        pl = _normalize_placement(
            {
                "id": row["id"],
                "centerYUp": row.get("centerYUp") or spec.get("center_y_up"),
                "sizeYUp": row.get("sizeYUp") or spec.get("size_y_up"),
                "pivotYUp": row.get("pivotYUp") or spec.get("pivot_y_up"),
                "rotationYDeg": row.get("rotationYDeg") or spec.get("rotation_y_deg", 0.0),
                "mirrorX": is_mirror,
            },
            str(row["id"]),
            donor["bounds"],
        )
        # Avoid duplicate placement IDs if already listed in donor.placements
        existing_ids = {p["id"] for p in donor["placements"]}
        if pl["id"] not in existing_ids:
            donor["placements"].append(pl)

    unique_list = [unique_map[cid] for cid in unique_order]

    # Propagate declared interfaces reciprocally so both isolated components know shared mating geometry
    for item in unique_list:
        cid = item["id"]
        for inf in list(item["interfaces"]):
            nb_id = inf.get("neighbourId")
            nb_contract = unique_map.get(nb_id)
            if nb_contract is None or nb_id == cid:
                continue
            nb_existing = {x["neighbourId"] for x in nb_contract["interfaces"]}
            if cid not in nb_existing:
                recip: dict[str, Any] = {
                    "neighbourId": cid,
                    "attachPointYUp": list(inf["attachPointYUp"]),
                    "attachNormalYUp": [round(-float(v), 6) for v in inf["attachNormalYUp"]],
                    "matingShape": inf["matingShape"],
                    "matingSizeM": list(inf["matingSizeM"]),
                    "clearanceToleranceM": inf["clearanceToleranceM"],
                    "source": "reciprocal_declared",
                }
                if inf.get("notes"):
                    recip["notes"] = inf["notes"]
                nb_contract["interfaces"].append(recip)

    # Fill derived neighbour interfaces where no explicit interface exists between touching components
    derived = _derive_neighbour_interfaces(unique_list, target_length)
    for item in unique_list:
        declared_neighbours = {inf["neighbourId"] for inf in item["interfaces"]}
        for d_inf in derived.get(item["id"], []):
            if d_inf["neighbourId"] not in declared_neighbours:
                item["interfaces"].append(d_inf)

    if include_budget:
        assert eff_budget is not None
        _allocate_budgets(
            unique_list,
            overall_budget=eff_budget,
            platform=plat,
            category=cat,
            budgets_data=budgets_data,
        )
    else:
        tex_cap = int((((cats.get(cat) or {}).get("texMax") or {}).get(plat)) or (2048 if plat == "pc" else 1024))
        texture_areas = []
        for item in unique_list:
            sx, sy, sz = item["bounds"]["sizeYUp"]
            area = 2.0 * (sx * sy + sy * sz + sz * sx)
            detail_factor = 1.0 + 0.12 * len(item.get("details") or [])
            texture_areas.append(max(area, 1e-4) * detail_factor)
        total_texture_area = sum(texture_areas)
        for texture_area, item in zip(texture_areas, unique_list):
            item.pop("_explicitTriangleBudget", None)
            explicit_tex = item.pop("_explicitTextureBudgetPx", None)
            inst_count = max(1, len(item["placements"]))
            if isinstance(explicit_tex, int) and 128 <= explicit_tex <= 4096:
                tex_px = explicit_tex
            else:
                frac = texture_area / max(total_texture_area, 1e-6)
                if plat == "mobile":
                    tex_px = min(tex_cap, 1024 if frac >= 0.25 else 512)
                else:
                    tex_px = min(tex_cap, 2048 if frac >= 0.30 else (1024 if frac >= 0.12 else 512))
            item["budget"] = {
                "instanceCount": inst_count,
                "textureBudgetPx": int(tex_px),
                "platform": plat,
                **({"category": cat} if cat else {}),
            }

    repeated_ids = [u["id"] for u in unique_list if len(u["placements"]) > 1]
    total_instances = sum(len(u["placements"]) for u in unique_list)
    total_details = sum(len(u.get("details") or []) for u in unique_list)
    iface_pairs = {
        (min(u["id"], str(inf.get("neighbourId") or "")), max(u["id"], str(inf.get("neighbourId") or "")))
        for u in unique_list
        for inf in (u.get("interfaces") or [])
        if inf.get("neighbourId")
    }
    total_interfaces = len(iface_pairs)
    total_joints = sum(1 for u in unique_list for inf in (u.get("interfaces") or []) if inf.get("joint"))

    result: dict[str, Any] = {
        "schemaVersion": CONTRACT_SCHEMA_VERSION,
        "jobId": job_id,
        "componentSetId": component_set.get("id"),
        "targetLengthM": round(target_length, 6),
        "platform": plat,
        "uniqueComponentCount": len(unique_list),
        "totalInstanceCount": total_instances,
        "repeatedComponents": repeated_ids,
        "metrics": {
            "distinctComponents": len(unique_list),
            "repeatedComponents": len(repeated_ids),
            "totalInstances": total_instances,
            "totalDetails": total_details,
            "totalInterfaces": total_interfaces,
            "totalJoints": total_joints,
        },
        "components": unique_list,
    }
    if cat:
        result["category"] = cat
    if include_budget and eff_budget is not None:
        result["overallTriangleBudget"] = eff_budget
    return result


def decide_parallel_mode(
    manifest: dict[str, Any],
    *,
    setting_mode: str = "auto",
    job_mode_override: str | None = None,
    budgets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Decide whether to build components in isolated parallel contexts or serially, with a one-line reason."""
    thresholds = load_parallel_thresholds(budgets)
    m = dict(manifest.get("metrics") or {})
    distinct = int(m.get("distinctComponents") or manifest.get("uniqueComponentCount") or len(manifest.get("components") or []))
    repeated = int(m.get("repeatedComponents") or len(manifest.get("repeatedComponents") or []))
    total_details = int(m.get("totalDetails") or 0)
    total_interfaces = int(m.get("totalInterfaces") or 0)
    total_joints = int(m.get("totalJoints") or 0)
    detail_load = (
        distinct * int(thresholds["detailWeightPerComponent"])
        + total_details * int(thresholds["detailWeightPerDetail"])
        + total_interfaces * int(thresholds["detailWeightPerInterface"])
        + total_joints * int(thresholds["detailWeightPerJoint"])
    )
    metrics_out = {
        "distinctComponents": distinct,
        "repeatedComponents": repeated,
        "totalInstances": int(m.get("totalInstances") or distinct),
        "totalDetails": total_details,
        "totalInterfaces": total_interfaces,
        "totalJoints": total_joints,
        "detailLoad": detail_load,
    }

    override = str(job_mode_override or "").strip().lower()
    if override in ("parallel", "on"):
        return {
            "mode": "parallel",
            "source": "job_override",
            "reason": tr("任务显式指定组件并行模式（共 {n} 个独立组件）", n=distinct),
            "metrics": metrics_out,
            "thresholds": thresholds,
        }
    if override in ("off", "serial"):
        return {
            "mode": "serial",
            "source": "job_override",
            "reason": tr("任务显式关闭组件并行，沿用单上下文顺序建模"),
            "metrics": metrics_out,
            "thresholds": thresholds,
        }

    eff_setting = str(setting_mode or "auto").strip().lower()
    if eff_setting == "off":
        return {
            "mode": "serial",
            "source": "setting",
            "reason": tr("已在设置中关闭组件并行建模，沿用单上下文顺序建模"),
            "metrics": metrics_out,
            "thresholds": thresholds,
        }

    min_distinct = int(thresholds["minDistinctComponents"])
    trigger_repeated = bool(thresholds["triggerOnRepeatedComponent"])
    max_load = int(thresholds["maxSingleContextDetailLoad"])

    reasons: list[str] = []
    if distinct >= min_distinct:
        reasons.append(tr("独立组件 {n} 个（≥{limit}）", n=distinct, limit=min_distinct))
    if trigger_repeated and repeated > 0:
        reasons.append(tr("含 {n} 类重复实例组件（一次建模多处复用）", n=repeated))
    if detail_load > max_load:
        reasons.append(tr("细节与接口负载 {load} 超过单上下文上限 {limit}", load=detail_load, limit=max_load))

    if reasons:
        return {
            "mode": "parallel",
            "source": "auto",
            "reason": tr("自动启用组件并行：{reasons}", reasons=tr("；", _="list separator").join(reasons)),
            "metrics": metrics_out,
            "thresholds": thresholds,
        }
    return {
        "mode": "serial",
        "source": "auto",
        "reason": tr(
            "独立组件 {n} 个、无重复件且细节负载 {load}≤{limit}，沿用单上下文顺序建模",
            n=distinct,
            load=detail_load,
            limit=max_load,
        ),
        "metrics": metrics_out,
        "thresholds": thresholds,
    }


def isolated_contract_payload(contract: dict[str, Any]) -> dict[str, Any]:
    """Return the strictly isolated contract dict handed to a single component run (no host paths)."""
    return {
        k: v
        for k, v in contract.items()
        if k != "sourceSheetPath" and not k.startswith("_")
    }


def write_component_contracts(
    job_dir: Path,
    manifest: dict[str, Any],
    *,
    decision: dict[str, Any] | None = None,
) -> Path:
    """Persist `contracts/manifest.json` and one isolated `contracts/<id>.json` per unique component."""
    cdir = Path(job_dir) / "contracts"
    cdir.mkdir(parents=True, exist_ok=True)
    to_save = dict(manifest)
    if decision is not None:
        to_save["decision"] = decision
    for comp in manifest.get("components") or []:
        cid = str(comp["id"])
        single = isolated_contract_payload(comp)
        tmp = cdir / f"{cid}.json.tmp"
        tmp.write_text(json.dumps(single, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(cdir / f"{cid}.json")
    manifest_path = cdir / "manifest.json"
    tmp_m = cdir / "manifest.json.tmp"
    tmp_m.write_text(json.dumps(to_save, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_m.replace(manifest_path)
    return manifest_path
