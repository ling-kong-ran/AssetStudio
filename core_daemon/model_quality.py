"""Explainable static-GLB checks on construction views, never held-out accuracy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .delivery_audit import _INPUT_ERRORS
from .fidelity import _fit_canvas
from .quality_render import PAD, SIZE, load_scene, render
from .store import Problem
from .voxel_carving import CANONICAL_VIEWS

# A strong edge in a painted source need not be a geometric crease. These
# overlays localize hypotheses for inspection, not ground truth segmentation.
_PALETTE = {
    "color_mismatch": (244, 169, 50),
    "texture_blur": (155, 115, 255),
    "texture_seam": (255, 75, 170),
    "geometry_edge_missing": (255, 225, 55),
    "silhouette_missing": (253, 74, 65),
    "silhouette_excess": (55, 192, 254),
}


def _percent(fraction):
    return round(100 * min(1.0, max(0.0, float(fraction))), 2)


def _contrast(rgb):
    # 2 px baseline in either direction. Include hue-only transitions.
    smooth = ndi.gaussian_filter(rgb.astype(np.float32), (0.6, 0.6, 0))
    dx, dy = np.gradient(smooth, axis=(0, 1))
    return 2 * np.hypot(dx, dy).max(axis=2)


def _creases(frame):
    # Second depth differences distinguish a step from a continuously sloped
    # plane. Normal jumps expose sharp folds even at constant depth.
    edges = np.zeros_like(frame.depth, dtype=bool)
    for axis in (0, 1):
        angle_step = np.linalg.norm(np.diff(frame.normal, axis=axis), axis=2)
        hit = angle_step > 2 * np.sin(np.deg2rad(18) / 2)
        edges.swapaxes(0, axis)[:-1] |= hit.swapaxes(0, axis)
        edges.swapaxes(0, axis)[1:] |= hit.swapaxes(0, axis)
        edges.swapaxes(0, axis)[1:-1] |= np.abs(np.diff(frame.depth, n=2, axis=axis)).swapaxes(0, axis) > 1.5
    return edges & ndi.binary_erosion(frame.rgba[:, :, 3] > 0, iterations=2)


def _regions(view, bbox, fields):
    """Return separated hot spots. The denominator is the reference foreground crop."""
    x0, y0, x1, y1 = bbox
    side = 48
    candidates = []
    for issue, field in fields.items():
        if not field.any():
            continue
        # Density of missing edge pixels is inherently lower than that of areas.
        if issue in ("geometry_edge_missing", "texture_blur", "texture_seam"):
            mass = ndi.maximum_filter(field, size=3)
        else:
            mass = field
        heat = ndi.uniform_filter(mass.astype(np.float32), size=side, mode="constant")
        for _ in range(2):
            y, x = np.unravel_index(heat.argmax(), heat.shape)
            severity = float(heat[y, x])
            if severity < 0.035:
                break
            x, y = int(x), int(y)
            heat[max(0, y - side) : y + side, max(0, x - side) : x + side] = 0
            # Even excess outside the tight reference crop identifies its
            # nearest boundary. canvasBBox separately records the true pixels.
            left, top = max(0, x - side // 2), max(0, y - side // 2)
            right, bottom = min(SIZE, x + side // 2), min(SIZE, y + side // 2)
            a, b = np.clip([left, right], x0, x1)
            c, d = np.clip([top, bottom], y0, y1)
            coords = [
                (min(a, x1 - 1) - x0) / (x1 - x0),
                (min(c, y1 - 1) - y0) / (y1 - y0),
                (max(b, x0 + 1) - x0) / (x1 - x0),
                (max(d, y0 + 1) - y0) / (y1 - y0),
            ]
            candidates.append(
                dict(
                    view=view,
                    issue=issue,
                    severity=round(severity, 4),
                    bbox01=[round(float(k), 5) for k in coords],
                    canvasBBox=[left, top, right, bottom],
                )
            )
    return candidates


def _compare(view, frame, source):
    rgb, mask = source if isinstance(source, tuple) else (None, source)
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or mask.sum() < 4:
        raise ValueError("参考轮廓为空")
    if rgb is not None and np.shape(rgb) != (*mask.shape, 3):
        raise ValueError("参考颜色和轮廓尺寸不同")
    ref, expected, layout = _fit_canvas(np.asarray(rgb) if rgb is not None else None, mask, SIZE, PAD)
    actual = frame.rgba[..., 3] > 0
    xs, ys = layout["offset"]
    a, b, c, d = layout["bbox"]
    bbox = [
        xs,
        ys,
        xs + max(1, round((c - a) * layout["scale"])),
        ys + max(1, round((d - b) * layout["scale"])),
    ]
    if not expected.any():
        raise ValueError("参考轮廓小于采样分辨率")
    interior = ndi.binary_erosion(expected & actual, iterations=4)
    metrics = {
        "referenceCanvasBBox": bbox,
        "silhouetteIoU": _percent((actual & expected).sum() / (actual | expected).sum()),
        "interiorPixels": int(interior.sum()),
    }
    fields = {"silhouette_missing": expected & ~actual, "silhouette_excess": actual & ~expected}
    if rgb is not None and interior.sum() >= 64:
        color = frame.rgba[..., :3].astype(np.float32)
        # Compare local colour blocks. Attenuate luminance error as the
        # reference may include lighting while the GLB pass is unlit.
        delta = ndi.gaussian_filter(ref - color, (1.25, 1.25, 0))
        luma = delta.mean(axis=2, keepdims=True)
        diff = np.mean(np.abs(delta - 0.6 * luma), axis=2)
        fields["color_mismatch"] = interior * np.clip((diff - 10) / 48, 0, 1)
        metrics["baseColorMatch"] = _percent(np.exp(-diff[interior] / 55).mean())
        contrast = _contrast(ref) * interior
        observed = _contrast(color) * interior
        strong = contrast >= 28
        metrics["referenceEdgePixels"] = int(strong.sum())
        geometry = _creases(frame) & interior
        metrics["clayEdgePixels"] = int(geometry.sum())
        near_geometry = ndi.maximum_filter(geometry, size=7)
        if strong.sum() >= 12:
            # Permit small camera/registration errors without counting the
            # reference silhouette as evidence of internal structure.
            support = float(near_geometry[strong].mean())
            # A noisy surface could put an edge near every reference feature.
            # Measure the reverse match as well. Do not reward extra creases.
            precision = float(ndi.maximum_filter(strong, size=7)[geometry].mean()) if geometry.any() else None
            metrics["clayEdgeSupport"] = _percent(support)
            metrics["clayEdgePrecision"] = _percent(precision) if precision is not None else None
            metrics["clayEdgeScore"] = _percent(support * np.sqrt(precision or 0.0))
            fields["geometry_edge_missing"] = strong & ~near_geometry
            ratio = np.minimum(1.0, ndi.maximum_filter(observed, size=5) / np.maximum(contrast, 1))
            metrics["contrastRetention"] = _percent(ratio[strong].mean())
            fields["texture_blur"] = strong * (1 - ratio)
        # Strong base colour jumps on smooth surfaces that have no nearby
        # source edge are seam candidates, including deliberate paint changes.
        jumps = (observed >= 48) & ~near_geometry & (ndi.maximum_filter(contrast, size=7) < 18)
        fields["texture_seam"] = jumps
        metrics["unexpectedColorJumpPixels"] = int(jumps.sum())
    return metrics, _regions(view, bbox, fields), fields


def _save(root, view, frame, fields):
    root.mkdir(exist_ok=True, parents=True)
    passes = {"color": frame.rgba, "clay": frame.clay()}
    if fields:
        overlay = np.full((SIZE, SIZE, 3), [24, 28, 36], np.uint8)
        foreground = frame.rgba[..., 3] > 0
        overlay[foreground] = frame.rgba[foreground, :3] * 0.35
        for name, color in _PALETTE.items():
            if name in fields:
                overlay[fields[name] > 0.3] = color
        passes["error"] = overlay
    files = {}
    for name, pixels in passes.items():
        file = root / f"{view}-{name}.png"
        Image.fromarray(pixels).save(file, compress_level=3)
        files[name] = str(file.resolve())
    return files


def _technical(delivery, budget, scores, evidence):
    triangles = delivery.get("triangles", 0)
    if triangles > 0 and budget > 0:
        degenerate = delivery.get("degenerateTriangles", 0)
        zero_uv = delivery.get("zeroAreaTexturedUVs", 0)
        # Independent budget and validity factors. No claims about draw-call
        # or frame-time performance on an unknown device.
        valid = (1 - degenerate / triangles) * (1 - zero_uv / triangles)
        scores["engine"] = _percent(min(1, budget / triangles) * valid)
        evidence["engine"] = dict(
            triangles=triangles,
            budget=budget,
            degenerateTriangles=degenerate,
            zeroAreaTexturedUVs=zero_uv,
            primitiveCount=delivery.get("surfaceCount"),
        )


def evaluate_model(
    path: Path,
    delivery: dict,
    *,
    masks=None,
    top_orientation="y_horiz",
    flip_top=(False, False),
    budget=8000,
    output_dir=None,
) -> dict:
    """Measure construction consistency. Never consume iso or held-out audit scores.

    Regions are in the tight reference foreground box (u right, v down) in
    the orientation actually supplied, including top-view flips. Missing
    dimensions are unknown, not zero. Images are optional CPU raster passes.
    """
    scores = dict.fromkeys(("structure", "detail", "surface", "texture", "material", "engine"))
    views, files, evidence = {}, {}, {}
    warnings, regions = [], []
    report = dict(
        method="static_glb_construction_views",
        scores=scores,
        views=views,
        regions=regions,
        renders=files,
        evidence=evidence,
        warnings=warnings,
        regionSpace="reference_foreground_bbox_uv_right_down",
        canvasSize=SIZE,
        errorColors=_PALETTE,
        limitations=[
            "仅衡量构建视图的一致性，不能证明未知面的还原度。",
            "参考色线可能是涂装或阴影，白模折线和色差仅用于定位疑点。",
            "静态双面深度测试使用基础色与网格法线，未模拟完整 PBR 或透明混合。",
            "材质检查只测参数覆盖和贴图有效性。引擎检查只测三角面预算、退化面和 UV。",
        ],
    )
    _technical(delivery, budget, scores, evidence)
    try:
        scene, lo, hi, authored, slots = load_scene(Path(path))
    except (*_INPUT_ERRORS, Problem, np.linalg.LinAlgError) as exc:
        warnings.append(f"静态渲染不可用：{exc}")
        return report
    material = delivery.get("surfaceMaterials", {})
    invalid = material.get("invalidMapCount", 0)
    constant = material.get("constantMapCount", 0)
    evidence["material"] = dict(
        authoredValidAreaPct=_percent(authored),
        shadingMapSlots=slots,
        invalidMaps=invalid,
        constantMaps=constant,
        activeRoughnessAreaPct=material.get("roughnessAreaPct"),
        activeMetallicAreaPct=material.get("metallicAreaPct"),
    )
    # A constant map is redundant but valid, unlike a broken binding.
    scores["material"] = _percent(authored * (1 - (invalid + 0.1 * constant) / max(1, slots)))
    refs = {}
    for key, pair in (masks or {}).items():
        name = str(key).strip().lower()
        if name == "iso":
            continue
        if name not in CANONICAL_VIEWS:
            raise ValueError(f"Unsupported view name '{key}'; expected one of {list(CANONICAL_VIEWS)}")
        refs[name] = pair
    cameras = dict.fromkeys(["front", "right", "top"] if output_dir is not None else [])
    cameras.update(refs)
    for view in cameras:
        try:
            frame = render(scene, lo, hi, view, top_orientation, flip_top)
            fields = {}
            if view in refs:
                views[view], local, fields = _compare(view, frame, refs[view])
                regions.extend(local)
            if output_dir is not None:
                files[view] = _save(Path(output_dir), view, frame, fields)
        except (*_INPUT_ERRORS, Problem) as exc:
            warnings.append(f"{view} 视角检查不完整：{exc}")
    regions.sort(key=lambda item: -item["severity"])

    def mean(key):
        found = [v[key] for v in views.values() if key in v]
        return round(sum(found) / len(found), 2) if found else None

    scores.update(
        structure=mean("silhouetteIoU"), detail=mean("clayEdgeScore"), surface=mean("baseColorMatch")
    )
    evidence["detail"] = dict(
        referenceContrastMin=28,
        creaseAngleDeg=18,
        depthSecondDifferencePx=1.5,
        tolerancePx=3,
        metric="mean(support * sqrt(precision))",
    )

    def color_steps(key):
        sampled = weighted = 0
        for node in delivery.get("nodes", []):
            seams = node.get("surfaceSeams", {})
            # Legacy reports contain only the aggregate. A present null means
            # no comparable samples in this group, not a reason to fall back.
            group = seams.get(key, seams.get("baseColorStep8bit"))
            if group:
                sampled += group["sampledEdges"]
                weighted += group["sampledEdges"] * group["aboveThresholdLengthPct"]
        return sampled, weighted / sampled if sampled else None

    all_sampled, all_jumps = color_steps("baseColorStep8bit")
    sampled, jumps = color_steps("sameMaterialBaseColorStep8bit")
    retention = mean("contrastRetention")
    stretch = delivery.get("uvStretch", {}).get("aboveLimitMappedAreaPct")
    evidence["texture"] = {
        "contrastRetention": retention,
        "stretchAbove4xPct": stretch,
        "sampledSplitEdges": all_sampled,
        "meanSplitColorJumpPct": round(all_jumps, 2) if all_sampled else None,
        "scoredSplitEdges": sampled,
        "scoredSplitColorJumpPct": round(jumps, 2) if sampled else None,
    }
    if retention is not None:
        continuity = (1 - 0.25 * (jumps or 0) / 100) * (1 - (stretch or 0) / 100)
        scores["texture"] = round(retention * continuity, 2)
    return report
