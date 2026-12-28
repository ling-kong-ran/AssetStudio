"""What the program checks on one finished part against its contract and its drawings, without asking a model: outline, size and
triangles, UVs and materials. Each check gets the same dict and keeps the audit of the file in it for the next one."""
from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .component_inspection import inspect_component
from .delivery_audit import audit_delivery
from .i18n import tr
from .local_reconstruction import reference_inputs
from .motion_edit import _get_buffer_bytes, _load_glb

MIN_OUTLINE_MATCH_PCT, FAIR_OUTLINE_MATCH_PCT = 55.0, 75.0
MAX_BUDGET_OVERRUN = 1.6
MAX_ASPECT_ERROR = 0.45


def shape_check(ctx: dict[str, Any]) -> dict[str, Any]:
    contract = ctx["contract"]
    master_path = Path(ctx["master_path"])
    out_dir = Path(ctx["out_dir"])

    sheet_src = contract.get("sourceSheetPath")
    sheet_dst = out_dir / "sheet.png"
    masks: dict[str, Any] = {}
    sheet_warning: str | None = None
    orientation = (ctx.get("config") or {}).get("topOrientation")
    if sheet_src and Path(str(sheet_src)).is_file():
        if Path(str(sheet_src)).resolve() != sheet_dst.resolve():
            shutil.copy2(Path(str(sheet_src)), sheet_dst)
        try:
            if orientation is None:
                masks, _ = reference_inputs(sheet_dst, None)
            else:
                from .component_sheets import fixed_views
                masks = fixed_views(sheet_dst)
                masks["right"] = masks.pop("side")
                masks.pop("iso")
        except Exception as exc:
            masks = {}
            sheet_warning = f"reference_inputs failed for {sheet_dst.name}: {exc}"

    audit = audit_delivery(master_path, masks=masks or None, top_orientation=orientation or "y_horiz", any_heading=orientation is None)
    ctx["audit"] = audit

    # Keep the six inspection cameras and every supplemental camera declared on the component sheet.
    inspect_item = {
        "id": contract["id"],
        "label": contract.get("label") or contract["id"],
        "details": contract.get("details") or [],
        "check": {
            "radialCounts": {
                k: {"expected": int(v)}
                for k, v in (contract.get("radialCounts") or {}).items()
            }
        } if contract.get("radialCounts") else {},
    }
    inspection = inspect_component(out_dir, master_path, inspect_item, top_orientation=orientation or "y_horiz",
                                   extra_views=(ctx.get("config") or {}).get("extraViews", ()))
    ctx["inspection"] = inspection

    issues: list[str] = []
    warnings: list[str] = list(inspection.get("inspectionWarnings") or [])
    if sheet_warning:
        warnings.append(sheet_warning)
    if not audit.get("triangles"):
        issues.append(tr("组件网格为空（0 三角面）"))

    mean_iou = audit.get("meanSilhouetteIoU")
    if masks and mean_iou is not None:
        if float(mean_iou) < MIN_OUTLINE_MATCH_PCT:
            issues.append(
                tr("组件轮廓与四视图平均重合率仅 {iou}%（低于 {min_iou}%），请对照 sheet.png 修正外形", iou=round(float(mean_iou), 1), min_iou=MIN_OUTLINE_MATCH_PCT)
            )
        elif float(mean_iou) < FAIR_OUTLINE_MATCH_PCT:
            warnings.append(tr("组件轮廓平均重合率 {iou}%，建议检查四视图贴合度", iou=round(float(mean_iou), 1)))

    for view, row in (inspection.get("clayRadialCounts") or {}).items():
        if row.get("status") == "mismatch":
            issues.append(
                tr("{view} 视角白模环形阵列预期 {expected} 个，检测到 {count} 个", view=view, expected=row.get("expected"), count=row.get("count"))
            )

    return {
        "ok": not issues,
        "issues": issues,
        "warnings": warnings,
        "triangles": audit.get("triangles"),
        "meanSilhouetteIoU": mean_iou,
        "perViewIoU": audit.get("perViewIoU"),
        "inspectionPath": inspection.get("inspectionPath"),
        "inspectionRenders": inspection.get("inspectionRenders"),
        "clayRadialCounts": inspection.get("clayRadialCounts"),
    }


def topology_scale_check(ctx: dict[str, Any]) -> dict[str, Any]:
    contract = ctx["contract"]
    master_path = Path(ctx["master_path"])

    audit = ctx.get("audit") or audit_delivery(master_path, top_orientation="y_horiz")
    ctx["audit"] = audit

    issues: list[str] = []
    warnings: list[str] = []

    tris = int(audit.get("triangles") or 0)
    degen = int(audit.get("degenerateTriangles") or 0)
    if tris <= 0:
        issues.append(tr("组件网格没有有效三角面"))
    if degen > 0:
        issues.append(tr("组件存在 {n} 个退化三角面，请清理零面积面", n=degen))

    tri_budget = int((contract.get("budget") or {}).get("triangleBudget") or 0)
    if tri_budget > 0 and tris > int(round(tri_budget * MAX_BUDGET_OVERRUN)):
        issues.append(
            tr("组件三角面数 {tris} 远超契约预算 {budget}（上限容差 {cap}）", tris=tris, budget=tri_budget, cap=int(round(tri_budget * MAX_BUDGET_OVERRUN)))
        )
    elif tri_budget > 0 and tris > tri_budget:
        warnings.append(tr("组件三角面数 {tris} 高于预算 {budget}，装配减面阶段将压缩", tris=tris, budget=tri_budget))

    # Compare mesh proportions against contract bounds.sizeYUp
    target_size = (contract.get("bounds") or {}).get("sizeYUp")
    bbox = audit.get("bounds") or {}
    actual_size = bbox.get("size")
    aspect_err = None
    if isinstance(target_size, list) and len(target_size) == 3 and isinstance(actual_size, list) and len(actual_size) == 3:
        t_arr = np.asarray(target_size, dtype=float)
        a_arr = np.asarray(actual_size, dtype=float)
        if np.all(t_arr > 1e-6) and np.all(a_arr > 1e-6):
            t_norm = t_arr / float(t_arr.max())
            a_norm = a_arr / float(a_arr.max())
            aspect_err = round(float(np.max(np.abs(a_norm - t_norm))), 3)
            if aspect_err > MAX_ASPECT_ERROR:
                warnings.append(
                    tr("组件长宽高比例与契约 sizeYUp 偏差 {err}（实际 {actual}，目标 {target}）", err=aspect_err, actual=[round(float(x), 3) for x in actual_size], target=[round(float(x), 3) for x in target_size])
                )

    return {
        "ok": not issues,
        "issues": issues,
        "warnings": warnings,
        "triangles": tris,
        "triangleBudget": tri_budget,
        "degenerateTriangles": degen,
        "actualSize": actual_size,
        "targetSize": target_size,
        "aspectError": aspect_err,
    }


def _inspect_glb_texture_sizes(glb_path: Path) -> list[dict[str, Any]]:
    sizes: list[dict[str, Any]] = []
    doc = _load_glb(glb_path)
    for idx, img in enumerate(doc.gltf.get("images") or []):
        if "bufferView" not in img:
            continue
        bv = doc.gltf["bufferViews"][img["bufferView"]]
        raw = _get_buffer_bytes(doc, bv["buffer"])
        start = bv.get("byteOffset", 0)
        payload = bytes(memoryview(raw)[start : start + bv["byteLength"]])
        with Image.open(io.BytesIO(payload)) as im:
            sizes.append({"index": idx, "name": img.get("name") or f"img_{idx}", "width": im.width, "height": im.height})
    return sizes


def uv_material_check(ctx: dict[str, Any]) -> dict[str, Any]:
    contract = ctx["contract"]
    master_path = Path(ctx["master_path"])
    cfg = ctx.get("config") or {}
    require_materials = bool(cfg.get("requireMaterials", False))

    audit = ctx.get("audit") or audit_delivery(master_path, top_orientation="y_horiz")
    ctx["audit"] = audit

    issues: list[str] = []
    warnings: list[str] = []

    uv_issues: list[str] = []  # the ones another unwrap solves
    zero_uv = int(audit.get("zeroAreaTexturedUVs") or 0)
    if zero_uv > 0:
        uv_issues.append(tr("组件存在 {n} 个零面积贴图 UV 三角面，请重新展开 UV", n=zero_uv))

    surf_mats = audit.get("surfaceMaterials") or {}
    invalid_maps = int(surf_mats.get("invalidMapCount") or 0)
    uv_only = min(invalid_maps, int(surf_mats.get("invalidUvMapCount") or 0))
    if uv_only and not zero_uv:
        uv_issues.append(tr("有 {n} 个材质贴图通道的 UV 无效，请重新展开 UV", n=uv_only))
    issues += uv_issues
    if invalid_maps > uv_only:
        issues.append(tr("组件包含 {n} 张损坏或无法读取的材质贴图", n=invalid_maps - uv_only))

    mat_count = int(surf_mats.get("materialCount") or audit.get("materialCount") or 0)
    if require_materials and mat_count <= 0:
        issues.append(tr("组件缺少 PBR 材质定义"))
    elif mat_count <= 0 and (contract.get("material") or contract.get("palette")):
        warnings.append(tr("组件尚未赋予材质，建议按契约材质与色板配置 PBR 材质"))

    tex_sizes = _inspect_glb_texture_sizes(master_path)
    tex_cap = int((contract.get("budget") or {}).get("textureBudgetPx") or 0)
    if tex_cap > 0:
        oversized = [t for t in tex_sizes if max(t["width"], t["height"]) > tex_cap]
        if oversized:
            warnings.append(
                tr("组件有 {n} 张贴图分辨率超过契约上限 {cap}px", n=len(oversized), cap=tex_cap)
            )

    return {
        "ok": not issues,
        "issues": issues,
        "uvIssues": uv_issues,
        "warnings": warnings,
        "zeroAreaTexturedUVs": zero_uv,
        "invalidMapCount": invalid_maps,
        "materialCount": mat_count,
        "textures": tex_sizes,
        "textureBudgetPx": tex_cap,
    }
