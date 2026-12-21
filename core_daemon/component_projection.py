"""Orthographic consistency and advisory checks for detached foreground details."""

from __future__ import annotations

import math

import numpy as np

# Screen right and down, respectively, in the assembly's Y-up frame.
_AXES = {"front": ("+X", "-Y"), "right": ("-Z", "-Y"), "top": ("-Z", "+X")}
_NAMES = {"iso": "斜视图", "front": "正视图", "right": "右视图", "top": "俯视图"}
_DIRECTION = {
    "front": "正视图从正前方平视，左右为宽度 X，上下为高度 Y，顶部朝上",
    "right": "右视图从右侧平视，前端朝左，左右为深度 Z，上下为高度 Y",
    "top": "俯视图从正上方垂直俯看，前端朝左，与右视图同向，左右为深度 Z，上下为宽度 X",
}


def repair_edges(key, before, after, mask):
    """Find straight high-contrast cuts on the union of local repair masks.

    Report in tile coordinates. A legitimate flat face can end at a mask
    boundary, so these are visual inspection hints, never automatic retries.
    """
    def jump(rgb, rows, cols):
        return np.abs(rgb[rows + 1, cols].astype(np.int16) - rgb[rows, cols]).max(axis=1)

    for axis in (0, 1):
        a, b, active = (np.swapaxes(data, 0, axis) for data in (before, after, mask))
        rows, cols = np.nonzero(active[1:] != active[:-1])
        if not len(rows):
            continue

        # Successive repairs can reuse the same boxes. A pre-existing cut
        # still needs review even if the new draft left that edge untouched.
        strong = jump(b, rows, cols) >= 64
        prior = jump(a, rows, cols)[strong]
        rows, cols = rows[strong], cols[strong]
        if not len(rows):
            continue
        breaks = np.flatnonzero((np.diff(rows) != 0) | (np.diff(cols) != 1)) + 1
        for run in np.split(np.arange(len(rows)), breaks):
            if len(run) < max(8, round(active.shape[1] * .012)):
                continue
            line = int(rows[run[0]]) + 1
            start, end = int(cols[run[0]]), int(cols[run[-1]]) + 1
            xy = [line, start, line, end] if axis else [start, line, end, line]
            persistent = bool(np.median(prior[run]) >= 64)
            yield {
                "code": "repair_edge",
                "view": key,
                "persistent": persistent,
                "segmentPx": xy,
                "lengthPx": len(run),
                "message": (
                    f"{_NAMES[key]}修订框边缘{'仍有' if persistent else '出现'} {len(run)} 像素的高反差直线，"
                    f"起点 ({xy[0]}, {xy[1]})。"
                    "核对是否截断结构，必要时扩大修订框并保留原底稿。"
                ),
            }


def _detached_fragments(key, view):
    """Look for small isolated regions without changing the projection masks."""
    import cv2

    rgb, mask = view
    fg = np.asarray(mask, dtype=bool)
    if not fg.any():
        return
    # The geometry mask can discard a small separate part. Recover contrast
    # only on a uniform studio background, never on a busy image border.
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    background = np.median(border, axis=0).astype(np.int16)
    spread = np.percentile(np.abs(border - background).max(axis=1), 95)
    if spread <= 14:
        fg = fg | (np.abs(rgb - background).max(axis=2) >= max(28, 3 * spread))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
    if count < 3:
        return
    order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
    main = order[0]
    _, _, w, h, area = map(int, stats[main])
    # No unambiguous main part in a group of peers.
    if area < 0.60 * fg.sum():
        return
    distances = None
    for index in order[1:]:
        x, y, width, height, pixels = map(int, stats[index])
        if pixels < max(36, 0.004 * area):
            break
        if pixels > 0.20 * area or min(width, height) < 5:
            continue
        if distances is None:
            distances = cv2.distanceTransform((labels != main).astype(np.uint8), cv2.DIST_L2, 5)
        box = np.s_[y : y + height, x : x + width]
        gap = float(distances[box][labels[box] == index].min())
        if gap < max(4, 0.01 * max(w, h)):
            continue
        dx, dy = centers[index] - centers[main]
        horizontal = "左" if dx < -0.08 * w else "右" if dx > 0.08 * w else ""
        vertical = "上" if dy < -0.08 * h else "下" if dy > 0.08 * h else ""
        if not horizontal and not vertical:
            continue
        position = horizontal + vertical + "方"
        yield {
            "view": key,
            "code": "detached_fragment",
            "status": "advisory",
            "position": position,
            "bboxPx": [x, y, width, height],
            "areaRatio": round(pixels / area, 5),
            "distancePx": round(gap, 1),
            "message": (
                f"{_NAMES[key]}主体{position}有独立轮廓，面积约为主体的 {pixels / area:.1%}，"
                f"距主体最近约 {gap:.1f} 像素。请对照原图核实是否为独立部件。"
            ),
            "correction": "核对其归属与连接方式，保留原图中确实分离的部件。",
        }


def _measure(mask):
    y, x = np.nonzero(mask)
    if len(x) < 16:
        return None
    w, h = int(np.ptp(x)) + 1, int(np.ptp(y)) + 1
    if min(w, h) < 4:
        return None
    crop = mask[y.min() : y.max() + 1, x.min() : x.max() + 1].astype(bool, copy=False)

    def symmetry(axis):
        other = np.flip(crop, axis)
        return round(int((crop & other).sum()) / int((crop | other).sum()), 4)

    # A second measurement ignores isolated marks and fine protrusions.
    def extent(coords):
        return float(np.ptp(np.quantile(coords, [0.005, 0.995]))) + 1

    return {
        "widthPx": w,
        "heightPx": h,
        "aspect": w / h,
        "trimmedAspect": extent(x) / extent(y),
        "mirrorLeftRightIoU": symmetry(1),
        "mirrorUpDownIoU": symmetry(0),
    }


def _error(actual, expected):
    return max(actual / expected, expected / actual) - 1


def _predict(ratios, top_front):
    # Width/height in each drawing is independent of its zoom.
    f, r, t = (ratios[k] for k in ("front", "right", "top"))
    if top_front == "down":  # f = X/Y, r = Z/Y, t = X/Z
        return {"front": r * t, "right": f / t, "top": f / r}
    return {"front": r / t, "right": f * t, "top": r / f}


def _unique_fit(fits):
    best, second, _ = sorted(fits, key=fits.get)
    if fits[best] <= 0.15 and fits[second] >= 0.35:
        return best
    return None


def _quarter_turn(ratios, planned, top_front):
    """Only assign blame when one axis swap clearly closes the aspect loop."""
    expected = _predict(ratios, top_front)
    if _error(ratios["top"], expected["top"]) < 0.55:
        return None
    fits = {k: _error(1 / v, expected[k]) for k, v in ratios.items()}
    turn = _unique_fit(fits)
    if turn or not planned:
        return turn
    # Dimensions may break a tie, but editing them must never hide a unique
    # geometric conflict. Require all three corrected aspects to fit the plan.
    for key, error in fits.items():
        fits[key] = max(
            error,
            *(_error(1 / v if k == key else v, planned[k]) for k, v in ratios.items()),
        )
    return _unique_fit(fits)


def analyze_projection(views, size_y_up=None, *, top_front="left"):
    """Inspect (rgb, mask) views, using the oblique view only for detached details.

    Only an unambiguous, stable axis swap is a mismatch. A symmetry cue or
    inaccurate size plan alone cannot establish a camera direction.
    """
    if top_front not in ("left", "down"):
        raise ValueError("top_front must be left or down")
    down = top_front == "down"
    screen_axes = {**_AXES, "top": ("+X", "+Z")} if down else _AXES
    direction = {**_DIRECTION, "top": "俯视图从正上方垂直俯看，前端朝下，左右为宽度 X，上下为深度 Z"} if down else _DIRECTION
    measured = {}
    issues = []

    def flag(view, code, message, correction, status="advisory"):
        issues.append(
            {
                "view": view,
                "code": code,
                "status": status,
                "message": message,
                "correction": correction,
            }
        )

    for key, axes in screen_axes.items():
        row = _measure(views[key][1]) if key in views else None
        if row:
            measured[key] = {**row, "axes": list(axes)}
        else:
            flag(
                key,
                "insufficient_mask",
                f"{_NAMES[key]}轮廓不足，无法核对投影。",
                direction[key] + "，完整展示轮廓。",
            )

    error_pct = None
    if len(measured) == 3:
        ratios = {k: v["aspect"] for k, v in measured.items()}
        trimmed = {k: v["trimmedAspect"] for k, v in measured.items()}
        expected = _predict(ratios, top_front)
        error_pct = round(100 * _error(ratios["top"], expected["top"]), 2)
        planned = {}
        if size_y_up is not None:
            x, y, z = map(float, size_y_up)
            if all(math.isfinite(v) and v > 0 for v in (x, y, z)):
                planned = {"front": x / y, "right": z / y, "top": x / z if down else z / x}
        for key, row in measured.items():
            row["expectedAspect"] = round(expected[key], 4)
            if planned:
                row["plannedAspect"] = round(planned[key], 4)
            for field in ("aspect", "trimmedAspect"):
                row[field] = round(row[field], 4)

        turn = _quarter_turn(ratios, planned, top_front)
        if turn and turn == _quarter_turn(trimmed, planned, top_front):
            flag(
                turn,
                "quarter_turn",
                f"{_NAMES[turn]}疑似旋转了 90°，轮廓宽高比为 {ratios[turn]:.2f}，"
                f"另两视图推算约为 {expected[turn]:.2f}。",
                f"只重绘{_NAMES[turn]}，保持其余视图不变。{direction[turn]}，"
                f"轮廓宽高比约为 {expected[turn]:.2f}。",
                "mismatch",
            )
        else:
            front, right, top = (measured[k] for k in ("front", "right", "top"))
            # Which screen axis represents the physical width depends on the top camera.
            lateral = top["mirrorLeftRightIoU" if down else "mirrorUpDownIoU"]
            longitudinal = top["mirrorUpDownIoU" if down else "mirrorLeftRightIoU"]
            if (
                front["mirrorLeftRightIoU"] >= 0.90
                and right["mirrorLeftRightIoU"] < 0.85
                and longitudinal >= 0.95 and longitudinal - lateral > 0.05
            ):
                flag(
                    "top",
                    "symmetry_axis",
                    f"正视图左右对称，俯视图更接近{'上下' if down else '左右'}对称，前后轴可能偏转了 90°。请核对成对细节。",
                    f"确认偏转后只重绘俯视图。{direction['top']}，正视图左右成对的细节在俯视图中应{'左右' if down else '上下'}对应。",
                )
            elif (
                front["mirrorLeftRightIoU"] >= 0.93
                and front["mirrorUpDownIoU"] < 0.80
                and max(top["mirrorUpDownIoU"], top["mirrorLeftRightIoU"]) < 0.72
            ):
                # Bounding ratios can agree even when an elevation was
                # drawn from above. Shape alone cannot prove a camera pose.
                flag(
                    "top",
                    "bilateral_conflict",
                    "正视轮廓左右高度对称，俯视轮廓两侧差异明显。核对是否混入斜视或存在单侧结构。",
                    f"若部件左右对称，请校正俯视。{direction['top']}，两侧结构沿中线对应，隐藏侧壁。",
                )
            if error_pct > 35:
                flag(
                    None,
                    "aspect_conflict",
                    f"三视图宽高比相互推算偏差 {error_pct:g}%，无法单独定位错误视角。",
                    "核对正视与俯视的宽度、正视与右视的高度、右视与俯视的深度，按同一组件比例重绘有偏差的视角。",
                )
            if planned:
                off = [k for k in ratios if _error(ratios[k], planned[k]) > 0.55]
                if off:
                    names = "、".join(_NAMES[k] for k in off)
                    flag(
                        None,
                        "size_conflict",
                        f"{names}的轮廓宽高比与装配尺寸不符，两者比值超过 1.55。",
                        "先核对装配尺寸 X、Y、Z，再检查对应视角的轮廓比例。",
                    )

    # Independent pieces can be legitimate. Never include these observations
    # in the automatic retry prompt or its list of affected camera angles.
    fragments = [
        fragment
        for key in _NAMES
        if views.get(key) is not None
        for fragment in _detached_fragments(key, views[key])
    ]
    status = "advisory" if issues or fragments else "consistent"
    if any(i["status"] == "mismatch" for i in issues):
        status = "mismatch"
    return {
        "status": status,
        "views": measured,
        "crossViewErrorPct": error_pct,
        "issues": issues + fragments,
        "redrawViews": [i["view"] for i in issues if i["view"]],
        "correction": "".join(i["correction"] for i in issues),
    }
