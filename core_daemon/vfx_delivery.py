"""Validate complete, portable VFX sources before committing a cloud unlock."""

import hashlib
import json
import re

from . import planner, vfx_export
from .store import Problem


def digest(spec):
    body = json.dumps(
        spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(body.encode()).hexdigest()


def verify(spec, expected=None):
    """Verify without changing the bytes covered by a historical receipt."""
    editable_graph(spec, expected)
    return spec


def editable_graph(spec, expected=None):
    """Authenticate the original source, then build a separate working copy."""
    from .vfx_design import sample
    from .vfx_flow import opacity_at
    from .vfx_raster import coverage

    try:
        if expected is not None and expected != digest(spec):
            raise ValueError("资源摘要与清单不符")
        if spec["kind"] not in vfx_export.KINDS or not re.fullmatch(
            "#[0-9a-fA-F]{6}", spec["color"]
        ):
            raise ValueError("类型或颜色无效")
        if (
            spec["category"] not in planner.VFX_PRIMARY_CATEGORIES
            or not spec["name"].strip()
        ):
            raise ValueError("分类或名称无效")
        graph = spec["graph"]
        if (spec.get("previewOnly") or spec.get("previewWatermarked")
                or graph.get("previewWatermarked") or graph.get("previewOnly")):
            raise ValueError("预览源不可交付")
        graph = planner.validate_vfx_graph_input(graph)
        if graph["version"] != 1 or not graph["layers"]:
            raise ValueError("缺少图层")
        if "design" not in graph:
            raise ValueError("特效需要是分层设计（带 design 字段），旧版固定图层不再支持")
        if not any(
            pose[4] > 0 and pose[5] > 0
            for layer in sample(graph, [1.0, 1.0, 1.0])
            if coverage(layer["shape"], layer.get("texture")).getbbox() is not None
            for f, frame in enumerate(layer["frames"])
            if opacity_at(layer, f) > 0
            for pose in frame
        ):
            raise ValueError("没有可用的图层")
        return graph
    except (
        planner.PlannerError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
    ) as exc:
        raise Problem(
            422, "特效源文件缺失或校验失败，请重新下载或联系发布者。"
        ) from exc
