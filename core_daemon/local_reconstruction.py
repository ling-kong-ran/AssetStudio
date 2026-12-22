"""Offline reconstruction and evidence reporting shared by MCP and local reference jobs."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from .fidelity import load_reference_views, load_view
from .i18n import tr
from .image_limits import MAX_FILE_BYTES, MAX_PIXELS, MAX_SIDE
from .store import Problem, Store, file_digest, inspect_glb_meta
from .voxel_carving import (
    CANONICAL_VIEWS,
    carve_multiview_voxel_mesh,
    refine_orthographic_views,
)


def local_file(value, *, image=False, within=None) -> Path:
    """A readable local file. `within` limits it to those directories (symlinks are resolved first)."""
    if not isinstance(value, (str, Path)) or not str(value).strip() or str(value).startswith(("\\\\", "//")):
        raise Problem(422, tr("请提供本地文件路径"))
    path = Path(value).expanduser().resolve()
    if str(path).startswith(("\\\\", "//")) or not path.is_file():
        raise Problem(404, tr("找不到本地文件 {name}", name=path.name))
    if within is not None and not any(path.is_relative_to(root) for root in within):
        raise Problem(
            422,
            f"{path.name} is outside the job directory. Write the file in your working directory, "
            "or pass the code inline as params.script.",
            code="PATH_OUTSIDE_JOB_DIR",
        )
    if image:
        too_large = Problem(413, tr("参考图过大：最多 {side} × {side} 像素", side=MAX_SIDE))
        if path.stat().st_size > MAX_FILE_BYTES:
            raise too_large
        try:
            with Image.open(path) as im:
                if im.format not in {"PNG", "JPEG", "WEBP"} or min(im.size) < 16:
                    raise Problem(422, tr("请使用有效的 PNG、JPEG 或 WebP 参考图"))
                if im.width * im.height > MAX_PIXELS:
                    raise too_large
        except (OSError, Image.DecompressionBombError) as exc:
            raise Problem(422, tr("无法解码参考图")) from exc
    return path


def checked_material_plan(material_plan) -> None:
    """The surface of a local reconstruction is the caller's reading of the concept; it is never assumed."""
    if not isinstance(material_plan, dict) or not all(
        type(material_plan.get(key)) in (int, float) and 0 <= material_plan[key] <= 1 for key in ("metallic", "roughness")
    ):
        raise Problem(422, tr("本地重建需要提供包含 metallic 和 roughness（0 到 1）的材质方案 material_plan"))


def _read_views(paths):
    if not isinstance(paths, dict):
        raise Problem(422, tr("views 需为视角名称到文件路径的映射"))
    sources = {}
    for raw, path in paths.items():
        k = str(raw).strip().lower()
        if k not in CANONICAL_VIEWS or k in sources:
            raise Problem(422, tr("视角无效或重复 {raw}（可选：{views}）", raw=raw, views=", ".join(CANONICAL_VIEWS)))
        sources[k] = local_file(path, image=True)
    axes = sum(
        bool(set(sources).intersection(pair))
        for pair in (("front", "back"), ("right", "left"), ("top", "bottom"))
    )
    if axes < 2:
        raise Problem(422, tr("需要至少两个相互垂直的正交视角。单张概念图请使用 concept_views"))
    return {k: load_view(sources[k], is_ref=True) for k in CANONICAL_VIEWS if k in sources}


def reference_inputs(ref_4view_path, views):
    """Load once for candidate generation and independent GLB readback."""
    if ref_4view_path is not None and views is not None:
        raise Problem(422, tr("四视图与分开的视图请二选一"))
    if ref_4view_path is not None:
        inputs = load_reference_views(local_file(ref_4view_path, image=True))
        inputs["right"] = inputs.pop("side")
        iso = inputs.pop("iso")[1]
        return inputs, iso
    return (_read_views(views) if views is not None else {}), None


def audit_asset(
    store,
    *,
    asset_id=None,
    source_glb_path=None,
    ref_4view_path=None,
    views=None,
    expected_parts=None,
    top_orientation=None,
    flip_top=None,
):
    """Read a real GLB without importing it or creating another asset revision."""
    from .delivery_audit import audit_delivery

    if bool(asset_id) == bool(source_glb_path):
        raise Problem(422, tr("请指定一个资产 ID 或本地 GLB"))
    path = store.asset_path(asset_id) if asset_id else local_file(source_glb_path)
    masks, iso = reference_inputs(ref_4view_path, views)
    orientation = top_orientation or ("y_horiz" if ref_4view_path else "x_horiz")
    if orientation not in ("x_horiz", "y_horiz"):
        raise Problem(422, tr("top_orientation 需要 x_horiz 或 y_horiz"))
    if flip_top is None:
        flip_top = (False, False)
    elif (
        not isinstance(flip_top, (list, tuple))
        or len(flip_top) != 2
        or not all(type(value) is bool for value in flip_top)
    ):
        raise Problem(422, tr("flip_top 需要两个布尔值，分别表示水平和垂直翻转"))
    return audit_delivery(
        path,
        masks=masks,
        expected_parts=expected_parts,
        top_orientation=orientation,
        flip_top=flip_top,
        iso_mask=iso,
    )


def measure_parts(views, *, target_length=None, top_y_horiz=False):
    """Bound colour clustering cost while retaining a unified metric coordinate frame."""
    from .reference_parts import measure_view_parts

    if not {"front", "right", "top"}.issubset(views):
        return {"parts": [], "unmatched": [], "pairedCandidates": [], "status": "missing_views"}
    images = {}
    for key in ("front", "right", "top"):
        rgb, mask = views[key]
        if key == "top" and not top_y_horiz:
            rgb, mask = np.rot90(rgb, -1), np.rot90(mask, -1)
        scale = min(1.0, 384 / max(mask.shape))
        if scale < 1.0:
            dims = tuple(max(1, round(n * scale)) for n in mask.shape[::-1])
            rgb = np.asarray(Image.fromarray(rgb).resize(dims, Image.Resampling.LANCZOS))
            mask = np.asarray(Image.fromarray(mask).resize(dims, Image.Resampling.NEAREST))
        if mask.sum() < 16:
            return {"parts": [], "unmatched": [], "pairedCandidates": [], "status": "insufficient_detail"}
        images["side" if key == "right" else key] = rgb, mask
    result = measure_view_parts(images, target_length=target_length)
    # Matched colour regions are observations, not a claim of semantic rig segmentation.
    return {
        "parts": [{k: v for k, v in rec.items() if k != "outlines"} for rec in result["parts"]],
        "pairedCandidates": result["pairedCandidates"],
        "topFlip": result["topFlip"],
        "unmatched": result["unmatched"][:24],
        "status": "measured",
        "scale": result["scale"],
    }


def reconstruct(
    store: Store,
    *,
    ref_4view_path=None,
    views=None,
    source_glb_path=None,
    name=None,
    parent_id=None,
    target_length=None,
    resolution=96,
    concept=False,
    edited_views=None,
    method="auto",
    material_plan=None,
    _reference=None,
    _refine=None,
):
    from .delivery_audit import audit_delivery
    from .component_loft import component_loft, UnsupportedShape

    if method not in ("auto", "component_loft", "visual_hull", "part_hull"):
        raise Problem(422, tr("method 需为 auto、component_loft、part_hull 或 visual_hull"))
    if sum(s is not None for s in (ref_4view_path, views, source_glb_path)) != 1:
        raise Problem(422, tr("请选择一种输入：四视图、分开的正交视图或原始 GLB"))
    if source_glb_path is not None:
        if method != "auto":
            raise Problem(422, tr("无损导入不支持重建方法"))
        if target_length is not None:
            raise Problem(422, tr("无损导入保留模型原始比例，请移除 target_length"))
        src = local_file(source_glb_path)
        stats = inspect_glb_meta(src)
        expected = file_digest(src)
        # Pass-through includes valid assets outside the triangle auditor's scope.
        try:
            delivery = audit_delivery(src)
            warnings = delivery["warnings"]
        except Problem as exc:
            delivery = None
            warnings = [tr("无法回读此格式的静态几何：{exc}", exc=exc)]
        asset = store.import_path(
            src,
            source="local",
            parent_id=parent_id,
            name=name or src.name,
            operation={"kind": "import", "sha256": expected},
        )
        path = store.asset_path(asset["id"])
        if asset["sha256"] != expected:
            raise Problem(409, tr("导入时源文件发生变化，无法确认逐字节一致"))
        return {
            "asset": asset,
            "path": str(path),
            "stats": stats,
            "warnings": warnings,
            "audit": {"method": "byte_copy", "exact": True, "sha256": expected, "delivery": delivery},
        }
    if type(resolution) is not int or not 32 <= resolution <= 192:
        raise Problem(422, tr("resolution 需为 32 到 192 的整数"))
    if target_length is not None and (
        type(target_length) not in (float, int) or not 0.001 <= target_length <= 10000
    ):
        raise Problem(422, tr("target_length 需为 0.001 到 10000 米"))
    checked_material_plan(material_plan)
    extent = float(target_length or (1.0 if concept else 2.0))
    inputs, iso = _reference if _reference is not None else reference_inputs(ref_4view_path, views)
    refine = _refine or {}
    if any(mask.sum() < 16 for _, mask in inputs.values()):
        raise Problem(422, tr("至少一个视角未识别到前景，请检查背景与视图布局"))
    warnings = []
    observed = set(edited_views or []) if concept else set(inputs)
    audit = {
        "exact": False,
        "method": "visual_hull",
        "constructionViews": list(inputs),
        "unobservedViews": [v for v in CANONICAL_VIEWS if v not in observed],
        "heldOut": None,
    }
    if concept:
        audit["inferredViews"] = [v for v in inputs if v not in (edited_views or [])]
        warnings.append(tr("概念图的未见区域由本地推断，草稿投影不能作为独立实拍证据。"))
    reference = inputs
    inputs = refine_orthographic_views(inputs)

    # A sheet uses the longitudinal axis across the top image. For loose files
    # infer the most likely orientation from the relative foreground dimensions.
    def aspect(mask):
        h, w = [np.ptp(v) + 1 for v in np.where(mask)]
        return w / h

    top_y = ref_4view_path is not None
    eligible = not concept and set(inputs) == {"top", "front", "right"}
    if eligible and not top_y:
        long_wide = aspect(inputs["right"][1]) / aspect(inputs["front"][1])
        top_y = (long_wide - 1) * (aspect(inputs["top"][1]) - 1) > 0
    measured = measure_parts(inputs, target_length=extent, top_y_horiz=top_y)
    pairs = measured["pairedCandidates"]
    audit["pairCount"] = len(pairs)
    audit["partDetection"] = measured["status"]
    isolated = bool(refine.get("independent") and not pairs)
    with tempfile.TemporaryDirectory(dir=store.stage) as tmp:
        path = Path(tmp) / "reconstruction.glb"
        delivery = None
        if method == "component_loft" and not eligible:
            raise Problem(422, tr("分件放样需要正、右、俯三个视图"))
        if eligible and method in ("auto", "component_loft") and (pairs or method == "component_loft" or isolated):
            normalized = dict(inputs)
            if not top_y:
                normalized["top"] = tuple(np.rot90(a, -1) for a in inputs["top"])
            # Candidate coordinates already include alignment flips. Apply the
            # same transform to the source RGB before sampling the profile.
            flip_l, flip_w = measured.get("topFlip", (False, False))
            axes = tuple(i for i, reverse in enumerate((flip_w, flip_l)) if reverse)
            normalized["top"] = tuple(np.flip(a, axis=axes) for a in normalized["top"])
            flip = [flip_l, flip_w] if top_y else [flip_w, flip_l]
            try:
                from .local_detail import longitudinal_zones

                options = {}
                if refine:
                    options = dict(
                        fusion=refine.get("fusion", False),
                        independent=isolated,
                        detail=True,
                        zones=longitudinal_zones(refine.get("regions", ()), top_y, flip),
                    )
                blob, stats = component_loft(
                    normalized, measured, resolution, material_plan=material_plan, **options
                )
                path.write_bytes(blob)
                delivery = audit_delivery(
                    path,
                    masks=reference,
                    expected_parts=stats["partNames"],
                    iso_mask=iso,
                    flip_top=flip,
                    top_orientation="y_horiz" if top_y else "x_horiz",
                )
                if (
                    (not isolated and not delivery["structure"]["independentPivotCandidates"])
                    or delivery["degenerateTriangles"]
                    or delivery["zeroAreaTexturedUVs"]
                    or min(delivery["perViewIoU"].values()) < 60
                    or delivery["meanSilhouetteIoU"] < 75
                ):
                    raise UnsupportedShape(tr("导出网格的轮廓、轴心或拓扑验收未通过"))
            except (UnsupportedShape, Problem) as exc:
                if isinstance(exc, Problem) and exc.status != 422:
                    raise
                if method == "component_loft":
                    raise Problem(422, tr("无法自动分件放样：{exc}", exc=exc)) from exc
                delivery = None
                audit["fallbackReason"] = str(exc)
                warnings.append(tr("分件放样不适用，改用轮廓交集。{exc}", exc=exc))
            else:
                audit["method"] = "component_loft"
                audit["topFlip"] = flip
                stats.update(
                    resolution=resolution,
                    textureCoveragePct=delivery["texturedAreaPct"],
                    topOrientation="y_horiz" if top_y else "x_horiz",
                )
                warnings.append(tr("按对称形状推测部件和轴心。遮挡区域、镜像侧面和厚度需结合原图确认。"))
        if delivery is None:
            from .multiview_glb import build_textured_glb

            split = method == "part_hull" or (method == "auto" and refine.get("partition") and not concept)
            mesh = carve_multiview_voxel_mesh(
                views={k: mask for k, (_, mask) in inputs.items()},
                resolution=resolution,
                target_extent=extent,
                prefer_sheet_axes=ref_4view_path is not None,
                sdf_smooth_sigma=0.5,
                top_orientation="x_horiz" if concept else "auto",
                refine_shape=True,
                refine_regions=refine.get("regions", ()),
                resolve_supports=bool(split or refine.get("resolve_supports")),
                part_views=inputs if split else None,
            )
            chunks = mesh.get("_parts")
            if method == "part_hull" and not chunks:
                raise Problem(422, tr("没有足够的跨视图几何证据分件，可尝试 auto 或补充正交视图"))
            if chunks and not mesh["isWatertight"]:
                raise Problem(422, tr("分件后的网格未闭合，未发布该候选"))
            blob, stats = build_textured_glb(
                mesh,
                inputs,
                inferred_views=audit.get("inferredViews", ()),
                complete=bool(refine),
                metallic=float(material_plan["metallic"]),
                roughness=float(material_plan["roughness"]),
                unobserved_fill=material_plan.get("unobservedFill"),
            )
            if "surfaceFit" in mesh:
                stats["surfaceFit"] = mesh["surfaceFit"]
                if mesh["surfaceFit"].get("supports", {}).get("applied"):
                    warnings.append(tr("遮挡处的薄连接层按支撑框架推断，相同轮廓也可能对应实心层板。"))
            path.write_bytes(blob)
            warnings.extend(stats.pop("warnings"))
            stats.update(
                {
                    k: mesh[k]
                    for k in (
                        "perViewIoU",
                        "meanSilhouetteIoU",
                        "resolution",
                        "topOrientation",
                        "nonManifoldEdges",
                        "isWatertight",
                        "bounds",
                    )
                }
            )
            if (mesh["topOrientation"] == "y_horiz") != top_y and eligible:
                measured = measure_parts(inputs, target_length=extent, top_y_horiz=not top_y)
                pairs = measured["pairedCandidates"]
                audit["pairCount"] = len(pairs)
                audit["partDetection"] = measured["status"]
            delivery = audit_delivery(
                path,
                masks=reference,
                expected_parts=[c["name"] for c in chunks] if chunks else None,
                top_orientation=mesh["topOrientation"],
                flip_top=mesh["_projection"]["flip_top"],
                iso_mask=iso,
            )
            if chunks:
                if (
                    not delivery["structure"]["independentPivotCandidates"]
                    or delivery["meshCount"] != len(chunks)
                    or delivery["degenerateTriangles"]
                    or delivery["zeroAreaTexturedUVs"]
                    or min(delivery["perViewIoU"].values()) < 60
                    or delivery["meanSilhouetteIoU"] < 75
                ):
                    raise Problem(422, tr("分件未通过部件、轴心、拓扑或参考轮廓检查"))
                audit["method"] = "part_hull"
                audit["components"] = stats["surfaceFit"]["partition"]["components"]
                if stats["surfaceFit"]["partition"].get("intersectingVoxels"):
                    warnings.append(tr("圆轴与相邻构件在内部相交。隐藏孔径没有图像证据，未自动切孔，运动和碰撞需要复核。"))
                warnings.append(tr("部件边界、厚度和局部轴心由正交视图推断，未观测到的内部接触面也已封闭。"))
            stats["silhouetteStage"] = "voxel_grid"
            audit["topFlip"] = list(mesh["_projection"]["flip_top"])
            warnings.append(tr("轮廓交集无法确定隐藏凹槽和内部结构。"))
        materials = delivery.get("surfaceMaterials", {})
        if materials.get("inferredAreaPct"):
            warnings.append(tr("{inferredAreaPct}% 表面积使用推断贴图，包含镜像或补全区域。", inferredAreaPct=format(materials['inferredAreaPct'], '.2f')))
        if materials.get("metallicRoughnessAreaPct"):
            warnings.append(tr("粗糙度和金属度来自图像和材质估计，无法从参考图测得真实物性。"))
        audit.update(
            delivery=delivery,
            heldOut=delivery.get("heldOut"),
            regionCount=len(measured["parts"]),
            partCount=delivery["meshCount"],
        )
        if not stats["isWatertight"]:
            warnings.append(tr("网格检测到 {n} 条非流形边。", n=stats['nonManifoldEdges']))
        if not measured["parts"] and not pairs and audit["method"] != "part_hull":
            warnings.append(tr("没有跨视图匹配的颜色区域，未确认独立零件。"))
        warnings = list(dict.fromkeys(warnings + delivery["warnings"]))
        operation = {
            "kind": "local_reconstruction",
            "stats": stats,
            "audit": audit,
            "pairedCandidates": pairs,
            "parts": measured["parts"],
            "warnings": warnings,
        }
        title = str(name or tr("本地重建")).strip().removesuffix(".glb")
        asset = store.import_path(
            path,
            source="local",
            parent_id=parent_id,
            operation=operation,
            name=title + ".glb",
            category="scene_prop",
            tags=["本地重建"],
        )
    return {
        "asset": asset,
        "path": str(store.asset_path(asset["id"])),
        "stats": stats,
        "audit": audit,
        "warnings": warnings,
        "parts": measured["parts"],
        "unmatched": measured["unmatched"],
        "pairedCandidates": pairs,
    }
