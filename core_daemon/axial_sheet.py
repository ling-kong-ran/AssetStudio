"""Fit one surface of revolution to three orthographic panels. Hold out the oblique view."""

from __future__ import annotations

import itertools
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from .local_reconstruction import reference_inputs
from .multiview_glb import _GLB
from .store import Problem
from .surface_materials import surface_material

# Rotate the three panels into local front/right/end cameras. In the writer's
# Z-up frame each row of the final matrix is a local axis in world coordinates.
_FRAMES = {
    "Y": (("front", 0), ("right", 0), ("top", 0), np.eye(3)),
    "X": (
        ("top", 2),
        ("front", 1),
        ("right", 1),
        np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]),
    ),
    "Z": (
        ("right", -1),
        ("top", -1),
        ("front", 2),
        np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]),
    ),
}


def _crop(rgb, mask):
    y, x = np.nonzero(mask)
    if not len(y) or min(np.ptp(y), np.ptp(x)) < 7:
        raise ValueError("正交视图没有足够的前景像素")
    box = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    return rgb[box], mask[box]


def _iou(a, b):
    return float(np.sum(a & b) / np.sum(a | b))


def _glint(rgb, region):
    """Thin reflections can cross the area threshold without a matte interior."""
    # A compact hole has an inscribed disc comparable to its area. Require both
    # a narrow streak and a strong intensity ramp *within* that streak. Uniform
    # background slots, including those masked by alpha, remain apertures.
    core = ndi.distance_transform_edt(np.pad(region, 1)).max()
    if np.pi * core**2 >= 0.2 * region.sum():
        return False
    low, mid = np.percentile(rgb[region].mean(axis=1), [10, 50])
    return mid >= 230 and mid - low >= 32


def _end(rgb, mask):
    """Only an enclosed background aperture can support a through bore."""
    h, w = mask.shape
    if min(h, w) < 16 or max(h, w) / min(h, w) > 1.08:
        raise ValueError("端面宽高比不符合圆形")
    y, x = np.ogrid[:h, :w]
    radial = np.hypot((x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5)
    filled = ndi.binary_fill_holes(mask)
    score = _iou(filled, radial <= 0.5)
    if score < 0.94:
        raise ValueError("端面缺少完整的圆形外轮廓")
    labels, _ = ndi.label(filled & ~mask)
    sizes = np.bincount(labels.ravel())
    holes = np.flatnonzero(sizes[1:] >= max(10, 0.0008 * filled.sum())) + 1
    boxes = ndi.find_objects(labels)
    glints = []
    for i in holes:
        box = boxes[i - 1]
        if i != labels[h // 2, w // 2] and _glint(rgb[box], labels[box] == i):
            glints.append(i)
    if glints:
        holes = np.setdiff1d(holes, glints)
        mask = mask | np.isin(labels, glints)
    if not len(holes):
        return score, 0.0, None, mask, len(glints)
    if len(holes) > 1 or labels[h // 2, w // 2] != holes[0]:
        raise ValueError("端面存在偏心孔或多个孔")
    radius = float(np.sqrt(sizes[holes[0]] / (np.pi * h * w)))
    inner = _iou(labels == holes[0], radial <= radius)
    if inner < 0.82 or _iou(mask, (radial <= 0.5) & (radial > radius)) < 0.88:
        raise ValueError("端面内孔与转轴不重合或不呈圆形")
    return score, radius, inner, mask, len(glints)


def _widths(mask):
    h, w = mask.shape
    left = mask.argmax(axis=1)
    right = w - mask[:, ::-1].argmax(axis=1)
    width = right - left
    symmetry = _iou(mask, mask[:, ::-1])
    if (
        not mask.any(axis=1).all()
        or symmetry < 0.91
        or mask.sum() < 0.982 * width.sum()
    ):
        raise ValueError("侧面轮廓偏心、不连续或有横向开口")
    return width / w, symmetry, h / w


def _fit(views, axis):
    *cameras, frame = _FRAMES[axis]
    front, right, top = [
        tuple(np.rot90(a, k) for a in views[name]) for name, k in cameras
    ]
    outer, bore, inner, end_mask, glints = _end(*top)
    top = top[0], end_mask
    a, sa, ha = _widths(front[1])
    b, sb, hb = _widths(right[1])
    if max(ha, hb) / min(ha, hb) > 1.15:
        raise ValueError("正、侧轮廓的高径比不一致")
    n = min(1536, max(len(a), len(b)))
    t = (np.arange(n) + 0.5) / n
    x, y = (v[(t * len(v)).astype(int)] for v in (a, b))
    agreement = float(np.minimum(x, y).sum() / np.maximum(x, y).sum())
    # Keep global agreement in the original frame. For the local outlier test,
    # allow a one-percent row offset at steps sampled at different scales.
    window = 2 * max(1, round(0.01 * n)) + 1
    unmatched = (
        (x > ndi.maximum_filter1d(y, window) + 0.2)
        | (y > ndi.maximum_filter1d(x, window) + 0.2)
        | (x < ndi.minimum_filter1d(y, window) - 0.2)
        | (y < ndi.minimum_filter1d(x, window) - 0.2)
    )
    if agreement < 0.92 or np.mean(unmatched) > 0.04:
        raise ValueError("两幅侧面截面变化不一致")
    radius = ndi.median_filter((x + y)[::-1] / 4, 3, mode="nearest")
    radius *= 0.5 / radius.max()
    if bore >= radius.min():
        raise ValueError("观测内孔大于最窄外径")
    evidence = {
        "endCircleIoU": outer,
        "holeCircleIoU": inner,
        "mirrorIoU": [sa, sb],
        "profileIoU": agreement,
        "endView": cameras[2][0],
        "highlightStreaks": glints,
    }
    return (front, right, top), frame, radius, (ha + hb) / 2, bore, evidence


def _profile(radius, height, resolution):
    """Retain abrupt jumps between stable spans. Smooth each continuous span independently."""
    n = len(radius)
    width = max(3, round(0.02 * n))
    jumps = np.flatnonzero(abs(np.diff(radius)) > max(1.8 * height / n, 0.018)) + 1
    breaks = [0]
    for group in np.split(jumps, np.flatnonzero(np.diff(jumps) > 2) + 1):
        if not len(group):
            continue
        a, b = group[0], group[-1]
        before, after = radius[max(0, a - width) : a], radius[b : b + width]
        change = abs(np.median(after) - np.median(before))
        if (
            min(len(before), len(after)) >= 2
            and change > 0.018
            and max(np.ptp(before), np.ptp(after)) < change * 0.35
        ):
            breaks.append(round((a + b) / 2))
    breaks.append(n)
    blocks = []
    for a, b in itertools.pairwise(breaks):
        segment = radius[a:b].copy()
        # A one-pixel disagreement in registration must not bevel a sharp edge.
        if a:
            segment[0] = segment[1]
        if b < n:
            segment[-1] = segment[-2]
        smooth = np.sqrt(
            ndi.gaussian_filter1d(segment**2, max(1.25, n / resolution * 0.6))
        )
        z = (np.arange(a, b) + 0.5) * height / n
        z[0], z[-1] = a * height / n, b * height / n
        meridian = np.column_stack((z, smooth)).astype(np.float32)
        tolerance = min(
            0.2 * (b - a) * height / n,
            max(0.55 * height / n, 0.20 * max(1.0, height) / resolution),
        )
        blocks.append(cv2.approxPolyDP(meridian, tolerance, False).reshape(-1, 2))
    rows = np.vstack(blocks).astype(float)
    rows[:, 1] *= 0.5 / rows[:, 1].max()
    rows[-1, 0] = height
    return rows


def _wrap(front, right, heights, length):
    """Bake a cylindrical chart from the reliable central arcs of both cameras."""
    w = min(1536, max(64, round(np.pi * max(front[1].shape[1], right[1].shape[1]))))
    h = min(1536, max(16, round(w * length / np.pi)))
    levels = np.interp(np.linspace(1, 0, h), heights[:, 0], heights[:, 1])
    theta = np.linspace(-np.pi, np.pi, w, dtype=np.float32)
    x, y = np.cos(theta), np.sin(theta)
    samples, weights, tones = [], [], []
    for (rgb, mask), across, cosine in ((front, x, -y), (right, y, x)):
        # Use the radius from this camera at this row. Sampling from the fitted
        # radius across a measured jump could otherwise bake in the background.
        rows = np.clip((1 - levels) * len(mask), 0, len(mask) - 1).astype(int)
        left = mask.argmax(1)[rows]
        right_edge = mask.shape[1] - 1 - mask[:, ::-1].argmax(1)[rows]
        cols = left[:, None] + (right_edge - left)[:, None] * (0.5 + 0.5 * across)
        colors = cv2.remap(
            rgb,
            cols.astype(np.float32),
            np.broadcast_to(rows[:, None], cols.shape).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        samples.append(colors)
        weights.append(np.maximum(0, cosine) ** 4)
        tones.append(np.median(colors[:, abs(across) < 0.6], axis=1))
    weight = weights[0] + weights[1]
    rgb = sum(c * w[None, :, None] for c, w in zip(samples, weights)) / np.maximum(
        weight[:, None], 1e-6
    )
    # Fade away from grazing views into the local band colour. Never duplicate
    # decals or letters on the unobserved side by reflecting a photograph.
    mix = np.clip((weight**0.25 - 0.18) / 0.32, 0, 1)[:, None]
    return (
        np.rint(rgb * mix + np.mean(tones, axis=0)[:, None, :] * (1 - mix))
        .clip(0, 255)
        .astype(np.uint8)
    )


def _mesh(views, frame, profile, bore, sides, scale, *, metallic, roughness):
    front, right, top = views
    dz, dr = np.diff(profile, axis=0).T
    distance = np.r_[0.0, np.cumsum(np.where(dz == 0, 0, np.hypot(dz, dr)))]
    height = profile[-1, 0]
    v = distance / distance[-1]
    chart = _wrap(
        front, right, np.column_stack((v, profile[:, 0] / height)), distance[-1]
    )
    writer = _GLB()
    side = surface_material(writer, "Side", image=chart, metallic=metallic, roughness=roughness)
    unseen = writer.inferred(side)
    end = surface_material(writer, "End", image=top[0], mask=top[1], metallic=metallic, roughness=roughness)
    hidden = surface_material(
        writer, "Hidden", color=np.median(chart[-1], axis=0), donor=(chart, None),
        metallic=metallic, roughness=roughness,
    )

    theta = np.linspace(-np.pi, np.pi, sides + 1)
    unit = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    unit[-1] = unit[0]
    vertical = np.array([0.0, 0.0, 1.0])
    groups = {}

    def add(material, pos, normals, uv, faces):
        groups.setdefault(material, []).append(
            (pos, np.broadcast_to(normals, pos.shape), uv, faces)
        )

    def ring(z, r):
        return unit * r + vertical * z

    def quads(n):
        i = np.arange(n - 1)
        return np.vstack(
            (
                np.column_stack((i, i + 1, i + n)),
                np.column_stack((i + 1, i + n + 1, i + n)),
            )
        )

    def horizontal(z, r0, r1, up, visible):
        outer = ring(z, r1)[:-1]
        if r0:
            pos = np.vstack((ring(z, r1), ring(z, r0)))
            faces = quads(sides + 1)
        else:
            pos = np.vstack((outer, vertical * z))
            ids = np.arange(sides)
            faces = np.column_stack((ids, (ids + 1) % sides, np.full(sides, sides)))
        add(
            end if visible else hidden,
            pos,
            vertical if up else -vertical,
            0.5 + pos[:, [1, 0]],
            faces if up else faces[:, ::-1],
        )

    # Split normal charts only at a real crease. The radial seam uses the same
    # positions and normals on both sides, but separate texture coordinates.
    angles = np.arctan2(-dr, dz)
    u = np.linspace(0, 1, sides + 1)
    for i, ((z0, r0), (z1, r1)) in enumerate(itertools.pairwise(profile)):
        if z1 == z0:
            horizontal(
                z0,
                min(r0, r1),
                max(r0, r1),
                r1 < r0,
                r1 < r0 and r1 >= profile[i + 1 :, 1].max(),
            )
            continue
        normals = []
        for j in (i - 1, i + 1):
            angle = angles[i]
            if 0 <= j < len(angles) and dz[j] and abs(angles[j] - angle) < np.pi / 4:
                angle = (angle + angles[j]) / 2
            normals.append(np.cos(angle) * unit + np.sin(angle) * vertical)
        # A shallow bevel is more legible from the end camera. Use it only
        # when the entire band is outside every higher ring's projected radius.
        if r0 - r1 >= z1 - z0 and r1 >= profile[i + 1 :, 1].max():
            pos = np.vstack((ring(z0, r0), ring(z1, r1)))
            add(end, pos, np.vstack(normals), 0.5 + pos[:, [1, 0]], quads(sides + 1))
            continue
        for a, b, mat in (
            (0, sides // 12, unseen),
            (sides // 12, 2 * sides // 3, side),
            (2 * sides // 3, sides, unseen),
        ):
            sl = slice(a, b + 1)
            pos = np.vstack((ring(z0, r0)[sl], ring(z1, r1)[sl]))
            uv = np.column_stack(
                (np.tile(u[sl], 2), np.repeat(1 - v[i : i + 2], b - a + 1))
            )
            add(mat, pos, np.vstack([n[sl] for n in normals]), uv, quads(b - a + 1))
    horizontal(height, bore, profile[-1, 1], True, True)
    horizontal(0.0, bore, profile[0, 1], False, False)
    if bore:
        n = sides + 1
        pos = np.vstack((ring(0, bore), ring(height, bore)))
        uv = np.column_stack((np.tile(u, 2), np.repeat([1.0, 0.0], n)))
        add(hidden, pos, np.vstack((-unit, -unit)), uv, quads(n)[:, ::-1])
    triangles = 0
    for mat, blocks in groups.items():
        pos, normals, uv, faces = zip(*blocks)
        offsets = np.cumsum([0] + [len(p) for p in pos[:-1]])
        indices = np.vstack([f + offset for f, offset in zip(faces, offsets)])
        writer.primitive(
            (np.vstack(pos) @ frame) * scale,
            np.vstack(normals) @ frame,
            np.vstack(uv),
            indices,
            mat,
        )
        triangles += len(indices)
    return writer, triangles


def reconstruct_axial(
    sheet: Path, output: Path, *, resolution: int, target_length: float,
    metallic: float | None = None, roughness: float | None = None,
) -> dict:
    """Revolve the measured meridian, preferring the vertical axis if ambiguous."""
    if type(resolution) is not int or not 32 <= resolution <= 192:
        raise Problem(422, "resolution 需要 32 至 192 的整数")
    if type(target_length) not in (int, float) or not 0.001 <= target_length <= 10000:
        raise Problem(422, "target_length 需要 0.001 到 10000 米")
    if metallic is None or roughness is None:
        raise Problem(422, "回转件重建需要显式提供 metallic 和 roughness 材质参数")
    if Path(sheet).resolve() == Path(output).resolve():
        raise Problem(422, "输出不能覆盖参考图")
    inputs, _ = reference_inputs(sheet, None)
    try:
        cropped = {k: _crop(*pair) for k, pair in inputs.items()}
        reasons = []
        for axis in _FRAMES:
            try:
                views, frame, radius, height, bore, evidence = _fit(cropped, axis)
                break
            except ValueError as exc:
                reasons.append(f"{axis} 轴：{exc}")
        else:
            raise ValueError("；".join(reasons))
        profile = _profile(radius, height, resolution)
        scale = target_length / max(1.0, height)
        sides = max(36, round(resolution / 12) * 12)
        writer, triangles = _mesh(views, frame, profile, bore, sides, scale, metallic=metallic, roughness=roughness)
        size = [scale] * 3
        size["XYZ".index(axis)] *= height
        warnings = ["背面、底面和其他不可见区域的颜色由邻近表面推断。"]
        if bore:
            warnings.append("端面中心的背景空洞按等径通孔重建，未观测到孔内截面变化。")
        stats = {
            "method": "axial_sheet",
            "axis": axis,
            "throughHole": bool(bore),
            "holeDiameter": 2 * bore * scale,
            "sizeYUp": size,
            "profile": (profile * scale).tolist(),
            "stepCount": int(np.count_nonzero(np.diff(profile[:, 0]) == 0)),
            "evidence": evidence,
            "triangles": triangles,
            "sides": sides,
            "warnings": warnings,
        }
        data = writer.pack(stats)
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_bytes(data)
        return stats
    except (ValueError, TypeError, ArithmeticError, cv2.error) as exc:
        raise Problem(422, f"回转件重建失败：{exc}") from exc
