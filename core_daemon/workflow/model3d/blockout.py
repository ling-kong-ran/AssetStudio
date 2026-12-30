"""`blockout`: boxes from the planned placements, laid over the concept image from the camera it was drawn with.

The concept image is one perspective picture. The camera is found by maximising the agreement of the box
silhouette with the foreground mask (and with per-part image boxes when the plan has them). Everything that
is rendered in the search is pure numpy/OpenCV so that thousands of evaluations fit in a few seconds.
"""

from __future__ import annotations

import colorsys
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import optimize

from . import outline_review
from .state import CONCEPT_INPUTS, concept_context
from ...component_assembly import placement_rotation
from ...i18n import tr
from ...store import Problem
from ... import glb_file
from ...motion_edit import _save_glb
from ...multiview_glb import _GLB
from .. import gates
from ..types import InterruptRequest, ResumeDecision

logger = logging.getLogger(__name__)

# How the numbers were calibrated: synthetic scenes (varied box dimensions and copy counts;
# elevation 25-60 deg, distance 3-8x the radius) were rendered from a known camera, the planned boxes were
# perturbed by known amounts and `estimate_camera` + `part_deviations` were run (27 scenes per row, per-part image
# boxes exact). Measured: exact plan IoU 0.90-0.99, part shift never above 0.034 of its image box, ratio <= 1.01.
#  - IOU_PASS 0.78: all sizes 1.15x too big gives IoU 0.82-0.94, 1.3x gives 0.75-0.82. A painted concept is never as
#    clean as a box silhouette, so there is no real-sample calibration; the bar is set so that a clearly wrong plan fails.
#  - PART_SHIFT 0.06: one part moved by 3% of its size lands 0.006-0.035 of its image box away, by 15% 0.017-0.122
#    (small only when the move is along the line of sight). Noise of exact plans stays below 0.035.
#  - PART_SCALE 1.15: one part 1.05x measures 1.04-1.05, 1.3x measures 1.29-1.30, exact plans at most 1.02.
#  - MIN_BOX: boxes smaller than 4% of the image are measured against 4%, a smaller part cannot be located better.
THRESHOLDS = {
    "IOU_PASS": 0.78,
    "PART_SHIFT": 0.06,
    "PART_SCALE": 1.15,
    "MIN_BOX": 0.04,
    "MASK_MIN": 0.03,
    "MASK_MAX": 0.97,
    "BORDER_FULL": 0.9,
    "AMBIGUOUS_GAP": 0.015,
    "AZIMUTH_DISTINCT_DEG": 12.0,
    "CHAMFER_WEIGHT": 1.0,
    "EVIDENCE_WEIGHT": 0.5,
}
MAX_SIDE = 160
ANALYSE_SIDE = 512
EL_RANGE = (4.0, 88.0)
RHO_RANGE = (1.6, 30.0)
_BOX = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], dtype=float)
_HULL_IDX = None


def box_corners(placements: list[dict[str, Any]]) -> np.ndarray:
    """(N, 8, 3) world corners (Y up) of every placement box, rotated about Y."""
    out = np.zeros((len(placements), 8, 3))
    for i, p in enumerate(placements):
        size = np.asarray(p["sizeYUp"], dtype=float)
        center = np.asarray(p["centerYUp"], dtype=float)
        local = _BOX * size
        rot = placement_rotation(p)
        out[i] = local @ rot.T + center
    return out


def _basis(az_deg: float, el_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right, up and the direction from the target to the eye (same convention as quality_render.orbit_frame)."""
    a, e = math.radians(az_deg), math.radians(el_deg)
    right = np.array([math.cos(a), 0.0, -math.sin(a)])
    eye = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    return right, np.cross(eye, right), eye


class _Scene:
    """Boxes plus what the camera search needs to know about them."""

    def __init__(self, placements: list[dict[str, Any]]) -> None:
        self.placements = placements
        self.corners = box_corners(placements)
        flat = self.corners.reshape(-1, 3)
        self.target = (flat.min(0) + flat.max(0)) / 2
        self.radius = float(np.linalg.norm(flat.max(0) - flat.min(0)) / 2) or 1.0
        self.rel = self.corners - self.target

    def project(self, az: float, el: float, rho: float) -> np.ndarray:
        """Unit-focal image plane coordinates (N, 8, 2) at distance rho * radius; y grows downwards."""
        right, up, eye = _basis(az, el)
        d = rho * self.radius
        depth = d - self.rel @ eye
        depth = np.maximum(depth, 1e-3 * d)
        x = (self.rel @ right) / depth * d
        y = -(self.rel @ up) / depth * d
        return np.stack([x, y], axis=-1)


class _Target:
    """The mask at working resolution with its distance fields and the optional per-part evidence."""

    def __init__(self, mask: np.ndarray, boxes: list[tuple[int, list[float]]]) -> None:
        h, w = mask.shape
        k = MAX_SIDE / max(h, w)
        self.w, self.h = max(8, round(w * k)), max(8, round(h * k))
        small = cv2.resize(mask.astype(np.uint8) * 255, (self.w, self.h), interpolation=cv2.INTER_AREA) > 127
        self.mask = small
        self.area = float(small.sum())
        edge = small & ~cv2.erode(small.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        self.edge = edge
        self.dist_to_edge = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)
        self.edge_pts = int(edge.sum())
        self.diag = math.hypot(self.w, self.h)
        ys, xs = np.nonzero(small)
        self.bbox = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        self.evidence = boxes
        self.kernel = np.ones((3, 3), np.uint8)


def _fit_view(raw: np.ndarray, tgt: _Target) -> tuple[float, float, float]:
    """Scale and offset (canvas px) that put the projected union bbox on the mask bbox."""
    lo, hi = raw.reshape(-1, 2).min(0), raw.reshape(-1, 2).max(0)
    mx0, my0, mx1, my1 = tgt.bbox
    sw, sh = max(hi[0] - lo[0], 1e-9), max(hi[1] - lo[1], 1e-9)
    scale = math.sqrt(((mx1 - mx0) * (my1 - my0)) / (sw * sh))
    tx = (mx0 + mx1) / 2 - scale * (lo[0] + hi[0]) / 2
    ty = (my0 + my1) / 2 - scale * (lo[1] + hi[1]) / 2
    return scale, tx, ty


def _silhouette(px: np.ndarray, tgt: _Target) -> np.ndarray:
    canvas = np.zeros((tgt.h, tgt.w), np.uint8)
    pts32 = np.round(px * 8).astype(np.int32)
    for corners in pts32:
        hull = cv2.convexHull(corners)
        cv2.fillConvexPoly(canvas, hull, 1, lineType=cv2.LINE_8, shift=3)
    return canvas.astype(bool)


def _evidence_score(px: np.ndarray, tgt: _Target) -> float:
    """Mean IoU between the projected boxes and the image boxes the plan gave."""
    total = 0.0
    for idx, box in tgt.evidence:
        c = px[idx]
        x0, y0 = c[:, 0].min() / tgt.w, c[:, 1].min() / tgt.h
        x1, y1 = c[:, 0].max() / tgt.w, c[:, 1].max() / tgt.h
        iw = min(x1, box[2]) - max(x0, box[0])
        ih = min(y1, box[3]) - max(y0, box[1])
        inter = max(iw, 0.0) * max(ih, 0.0)
        union = (x1 - x0) * (y1 - y0) + (box[2] - box[0]) * (box[3] - box[1]) - inter
        total += inter / union if union > 0 else 0.0
    return total / len(tgt.evidence)


def _measure(scene: _Scene, tgt: _Target, x: np.ndarray, fit: bool = False) -> dict[str, Any]:
    """Score of one camera. x = az, el, log rho, log scale, tx, ty (the last three only used when not `fit`)."""
    az, el, rho = float(x[0]), float(x[1]), float(math.exp(x[2]))
    raw = scene.project(az, el, rho)
    if fit:
        scale, tx, ty = _fit_view(raw, tgt)
    else:
        scale, tx, ty = float(math.exp(x[3])), float(x[4]), float(x[5])
    px = raw * scale + np.array([tx, ty])
    sil = _silhouette(px, tgt)
    inter = float(np.count_nonzero(sil & tgt.mask))
    union = float(np.count_nonzero(sil | tgt.mask))
    iou = inter / union if union else 0.0
    sil_edge = sil & ~cv2.erode(sil.astype(np.uint8), tgt.kernel).astype(bool)
    n_edge = int(sil_edge.sum())
    if n_edge and tgt.edge_pts:
        a = float(tgt.dist_to_edge[sil_edge].mean())
        back = cv2.distanceTransform((~sil_edge).astype(np.uint8), cv2.DIST_L2, 3)
        b = float(back[tgt.edge].mean())
        chamfer = (a + b) / 2 / tgt.diag
    else:
        chamfer = 1.0
    score = iou - THRESHOLDS["CHAMFER_WEIGHT"] * chamfer
    evidence = None
    if tgt.evidence:
        evidence = _evidence_score(px, tgt)
        score += THRESHOLDS["EVIDENCE_WEIGHT"] * evidence
    penalty = max(0.0, EL_RANGE[0] - el) + max(0.0, el - EL_RANGE[1])
    penalty += max(0.0, math.log(RHO_RANGE[0]) - x[2]) + max(0.0, x[2] - math.log(RHO_RANGE[1]))
    return {"score": score - 0.05 * penalty, "iou": iou, "chamfer": chamfer, "evidence": evidence,
            "x": np.array([az, el, x[2], math.log(scale), tx, ty]), "px": px, "sil": sil}


def _angle_gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def distinct_direction(view, other):
    return (_angle_gap(view["azimuthDeg"], other["azimuthDeg"]) > THRESHOLDS["AZIMUTH_DISTINCT_DEG"]
            or abs(view["elevationDeg"] - other["elevationDeg"]) > 8.)


def _refine(scene: _Scene, tgt: _Target, start: np.ndarray) -> dict[str, Any]:
    def cost(v: np.ndarray) -> float:
        return -_measure(scene, tgt, v)["score"]

    span = max(tgt.w, tgt.h)
    simplex = np.vstack([start] + [start + np.eye(6)[i] * step for i, step in
                                   enumerate([8.0, 6.0, 0.25, 0.08, 0.03 * span, 0.03 * span])])
    res = optimize.minimize(cost, start, method="Nelder-Mead",
                            options={"initial_simplex": simplex, "maxiter": 220, "xatol": 0.05, "fatol": 1e-5})
    return _measure(scene, tgt, res.x)


def _starts(scene: _Scene, tgt: _Target, hint: dict[str, Any] | None) -> list[np.ndarray]:
    rows = []
    for az in range(0, 360, 15):
        for el in (15, 30, 45, 60, 75):
            for rho in (3.0, 7.0):
                rows.append(_measure(scene, tgt, np.array([az, el, math.log(rho), 0, 0, 0]), fit=True))
    rows.sort(key=lambda r: -r["score"])
    chosen: list[dict[str, Any]] = []
    for r in rows:
        if all(_angle_gap(r["x"][0], c["x"][0]) > 20 or abs(r["x"][1] - c["x"][1]) > 12 for c in chosen):
            chosen.append(r)
        if len(chosen) >= 8:
            break
    starts = [r["x"] for r in chosen]
    if hint and hint.get("azimuthDeg") is not None:
        for rho in (3.0, 7.0):
            guess = np.array([float(hint["azimuthDeg"]), float(hint.get("elevationDeg") or 35.0), math.log(rho)])
            starts.append(_measure(scene, tgt, np.concatenate([guess, [0, 0, 0]]), fit=True)["x"])
    if hint and hint.get("linePrior"):
        prior = hint["linePrior"]
        # Preserve all ordinary candidates. A line estimate is only an extra
        # seed. Its fit must compete on the same silhouette and box evidence.
        for quadrant in range(4):
            az = prior["azimuthMod90"] + 90 * quadrant
            el = prior["elevationDeg"]
            rho = 5.
            for _ in range(2):
                scale, _, _ = _fit_view(scene.project(az, el, rho), tgt)
                rho = float(np.clip(tgt.w / (prior["inverseFocalWidths"] * scale * scene.radius), *RHO_RANGE))
            guess = np.array([az, el, math.log(rho), 0, 0, 0])
            starts.append(_measure(scene, tgt, guess, fit=True)["x"])
    return starts


def estimate_camera(
    mask: np.ndarray, placements: list[dict[str, Any]], hint: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Camera of the concept image. Placements may carry `imageBox` = [x0, y0, x1, y1] normalised to the image."""
    if not placements:
        raise ValueError("estimate_camera needs at least one placement")
    scene = _Scene(placements)
    evidence = [(i, [float(v) for v in p["imageBox"]]) for i, p in enumerate(placements) if p.get("imageBox")]
    tgt = _Target(mask, evidence)
    results = [_refine(scene, tgt, s) for s in _starts(scene, tgt, hint)]
    results.sort(key=lambda r: -r["score"])
    # Nelder-Mead stops early on the long valley of scale against distance; a restart from its own answer fixes most.
    results = [_refine(scene, tgt, r["x"]) for r in results[:4]] + results[4:]
    results.sort(key=lambda r: -r["score"])
    distinct: list[dict[str, Any]] = []
    for r in results:
        if all(_angle_gap(r["x"][0], c["x"][0]) > THRESHOLDS["AZIMUTH_DISTINCT_DEG"]
               or abs(r["x"][1] - c["x"][1]) > 8 for c in distinct):
            distinct.append(r)
    best = distinct[0]
    near = [r for r in distinct if best["score"] - r["score"] <= THRESHOLDS["AMBIGUOUS_GAP"]]
    if len(near) > 1 and hint and hint.get("azimuthDeg") is not None:
        best = min(near, key=lambda r: _angle_gap(r["x"][0], float(hint["azimuthDeg"])))
    return _describe(scene, tgt, best, near if len(near) > 1 else [], mask.shape)


def _describe(scene: _Scene, tgt: _Target, best: dict[str, Any], near: list[dict[str, Any]],
              shape: tuple[int, int]) -> dict[str, Any]:
    def view(r: dict[str, Any]) -> dict[str, Any]:
        x = r["x"]
        d = math.exp(x[2]) * scene.radius
        focal = math.exp(x[3]) * d
        return {
            "azimuthDeg": round(float(x[0]) % 360.0, 2), "elevationDeg": round(float(x[1]), 2),
            "fovDeg": round(math.degrees(2 * math.atan(tgt.h / 2 / focal)), 2), "distance": round(d, 4),
            "target": [round(float(v), 4) for v in scene.target], "roll": 0,
            "iou": float(r["iou"]), "score": round(float(r["score"]), 4),
            # canvas px of the working resolution -> normalised image coordinates
            "image": {"scale": math.exp(x[3]) / tgt.w, "offset": [float(x[4]) / tgt.w, float(x[5]) / tgt.h],
                      "aspect": [tgt.w, tgt.h]},
            "evidence": None if r["evidence"] is None else round(float(r["evidence"]), 4),
        }

    out = view(best)
    out["confidence"] = round(float(max(0.0, min(1.0, best["iou"] - 3 * best["chamfer"] + 0.1))), 3)
    out["ambiguous"] = bool(near)
    out["candidates"] = [view(r) for r in near]
    out["_x"] = [float(v) for v in best["x"]]
    out["_size"] = [int(shape[1]), int(shape[0])]
    return out


def world_camera_direction(camera: dict[str, Any], centre: list[float] | None) -> np.ndarray | None:
    """Direction from a world point to the concept camera, in Y-up axes."""
    if camera.get("azimuthDeg") is None or camera.get("elevationDeg") is None:
        return None
    _, _, direction = _basis(camera["azimuthDeg"], camera["elevationDeg"])
    if camera.get("distance") and camera.get("target") and centre:
        eye = np.asarray(camera["target"]) + camera["distance"] * direction
        direction = eye - np.asarray(centre)
        norm = np.linalg.norm(direction)
        if norm < 1e-9:
            return None
        direction /= norm
    return direction


def part_camera_direction(camera: dict[str, Any], place: dict[str, Any]) -> list[float] | None:
    """Direction to the concept camera, in the unplaced part's Blender (+Z up) space."""
    direction = world_camera_direction(camera, place.get("centerYUp"))
    if direction is None:
        return None
    x, y, z = placement_rotation(place).T @ direction
    return [float(-x if place.get("mirrorX") else x), float(-z), float(y)]


CONCEPT_SENSOR_MARGIN = 1.06


def concept_projection(camera: dict[str, Any]) -> dict[str, Any] | None:
    """Carry the fitted perspective into square Blender previews, preserving aspect and centre."""
    try:
        x, y, z = map(float, camera["target"])
        distance = float(camera["distance"])
        image = camera["image"]
        w, h = map(float, image["aspect"])
        cx, cy = map(float, image["offset"])
        scale = float(image["scale"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(map(math.isfinite, [x, y, z, distance, w, h, cx, cy, scale])) or min(distance, w, h, scale) <= 0:
        return None
    # A small border keeps the silhouette measurable at the sensor edge.
    sensor = max(w, h) * CONCEPT_SENSOR_MARGIN
    focal = distance * scale * w / sensor
    if not 1 <= 36 * focal <= 5000:
        return None
    return {"target": [x, -z, y], "distance": distance, "focal": focal,
            "shiftX": (0.5 - cx) * w / sensor, "shiftY": (cy - 0.5) * h / sensor}


def project_boxes(camera: dict[str, Any], placements: list[dict[str, Any]]) -> np.ndarray:
    """(N, 8, 2) corners of the boxes in normalised image coordinates for an estimated camera."""
    scene = _Scene(placements)
    scene.target = np.asarray(camera["target"], dtype=float)
    scene.rel = scene.corners - scene.target
    d = float(camera["distance"])
    # Public camera fields survive checkpointing. Optimizer vectors do not.
    w, h = camera["image"]["aspect"]
    px = scene.project(camera["azimuthDeg"], camera["elevationDeg"], d / scene.radius)
    scale = float(camera["image"]["scale"]) * w
    return px * scale / np.array([w, h]) + np.asarray(camera["image"]["offset"])


def _deviation(name, box, bounds):
    x0, y0, x1, y1 = bounds
    iw, ih = max(box[2] - box[0], THRESHOLDS["MIN_BOX"]), max(box[3] - box[1], THRESHOLDS["MIN_BOX"])
    dx = float(((x0 + x1) - (box[0] + box[2])) / 2)
    dy = float(((y0 + y1) - (box[1] + box[3])) / 2)
    ratio = math.sqrt(max(x1 - x0, 1e-6) * max(y1 - y0, 1e-6) / (max(box[2] - box[0], 1e-6) * max(box[3] - box[1], 1e-6)))
    return {"id": name, "dx": dx, "dy": dy, "shift": math.hypot(dx / iw, dy / ih), "ratio": ratio}


def part_deviations(camera: dict[str, Any], placements: list[dict[str, Any]], *, visibility=False) -> list[dict[str, Any]]:
    """Compare full boxes or depth-tested visible extents, keeping the same tolerances."""
    projected = project_boxes(camera, placements)
    observations = {}
    if visibility and len(placements) > 1:
        from .box_visibility import consensus

        observations = consensus(camera, placements, projected)
    rows = []
    for p, corners in zip(placements, projected):
        box = p.get("imageBox")
        if not box:
            continue
        x0, y0, x1, y1 = corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()
        row = _deviation(p["id"], box, (x0, y0, x1, y1))
        partial = observations.get(p["id"])
        if partial:
            row["visibleFraction"] = partial["visibleFraction"]
            if "bounds" in partial:
                visible = _deviation(p["id"], box, partial["bounds"])
                # Both centre and scale have to be explained by occlusion.
                # Never mix the smaller of two errors on separate axes.
                if (visible["shift"] < row["shift"]
                        and abs(math.log(visible["ratio"])) < abs(math.log(row["ratio"]))):
                    row = {**visible, "visibleFraction": partial["visibleFraction"], "visibleOnly": True}
            elif partial["visibleFraction"] == 0:
                row["hidden"] = True
        rows.append(row)
    return rows


def placement_suggestions(camera: dict, placements: list[dict]) -> dict[str, list[float]]:
    """Invert small, evidenced centre errors on the horizontal plane.

    Preserve support height. A single view cannot establish depth for a low
    camera or a truncated box. These suggestions require contact review.
    """
    if (camera.get("ambiguous") or not camera.get("image") or not camera.get("distance")
            or not camera.get("target") or float(camera.get("elevationDeg", 0)) < 15):
        return {}
    edits = {}
    for item in placements:
        box = item.get("imageBox")
        if not box or min(*box[:2], 1 - box[2], 1 - box[3]) <= 0.005:
            continue
        error = part_deviations(camera, [item])[0]
        if (not THRESHOLDS["PART_SHIFT"] < error["shift"] <= 0.45
                or not 1 / THRESHOLDS["PART_SCALE"] <= error["ratio"] <= THRESHOLDS["PART_SCALE"]):
            continue
        center = np.asarray(item["centerYUp"], dtype=float)
        size = np.asarray(item["sizeYUp"], dtype=float)
        step = max(1e-6, float(size.max()) * 1e-3)
        baseline = np.array([error["dx"], error["dy"]])
        jacobian = []
        for axis in (0, 2):
            trial = center.copy()
            trial[axis] += step
            shifted = part_deviations(camera, [{**item, "centerYUp": trial}])[0]
            jacobian.append((np.array([shifted["dx"], shifted["dy"]]) - baseline) / step)
        matrix = np.asarray(jacobian).T
        if np.linalg.cond(matrix) > 8:
            continue
        delta = np.linalg.solve(matrix, -baseline)
        if np.linalg.norm(delta) > 0.4 * max(size[0], size[2]):
            continue
        updated = center.copy()
        updated[[0, 2]] += delta
        candidate = np.round(updated, 5).tolist()
        after = part_deviations(camera, [{**item, "centerYUp": candidate}])[0]
        if after["shift"] < error["shift"] * 0.25 and not deviation_issues([after]):
            edits[item["id"]] = candidate
    return edits


def deviation_issues(rows: list[dict[str, Any]]) -> list[str]:
    issues = []
    for r in rows:
        if r.get("hidden"):
            issues.append(f"{r['id']} is hidden by other boxes although a visible region was marked. Check depth and overlap.")
            continue
        parts = []
        if r["shift"] > THRESHOLDS["PART_SHIFT"]:
            if r["dx"]:
                parts.append(f"{abs(r['dx']):.2%} of the image width too far {'left' if r['dx'] < 0 else 'right'}")
            if r["dy"]:
                parts.append(f"{abs(r['dy']):.2%} of the image height too far {'up' if r['dy'] < 0 else 'down'}")
            parts.append(f"combined shift {r['shift']:.2%} of its marked dimensions "
                         f"(limit {THRESHOLDS['PART_SHIFT']:.2%}, dimensions floored at {THRESHOLDS['MIN_BOX']:.2%} of frame)")
        if r["ratio"] > THRESHOLDS["PART_SCALE"]:
            parts.append(f"{r['ratio']:.1f}x too large")
        elif r["ratio"] < 1 / THRESHOLDS["PART_SCALE"]:
            parts.append(f"{r['ratio']:.1f}x too small")
        if parts:
            issues.append(f"{r['id']} is " + ", ".join(parts) + " compared with where the concept image shows it")
    return issues


# ---------------------------------------------------------------------------
# mask, files
# ---------------------------------------------------------------------------

def concept_mask(image: Image.Image, *, measurement=None) -> tuple[np.ndarray | None, str | None]:
    """Foreground mask of the concept at analysis resolution, or (None, reason) when it cannot be trusted."""
    mask, _ = outline_review.foreground(image, measurement=measurement)
    return _validate_mask(mask)


def _validate_mask(mask):
    share = float(mask.mean())
    if share < THRESHOLDS["MASK_MIN"]:
        return None, f"the foreground covers only {share:.1%} of the image"
    if share > THRESHOLDS["MASK_MAX"]:
        return None, f"the foreground covers {share:.1%} of the image"
    # The mask code clears the outermost pixels, so look at a ring just inside them.
    ring = np.concatenate([mask[5:12].ravel(), mask[-12:-5].ravel(), mask[:, 5:12].ravel(), mask[:, -12:-5].ravel()])
    if ring.size and ring.mean() >= THRESHOLDS["BORDER_FULL"]:
        return None, "the foreground touches the whole border, the background was not separated"
    return mask, None


def _color(tag: str, index: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((index * 0.381966) % 1.0, 0.55, 0.85)
    return int(r * 255), int(g * 255), int(b * 255)


_FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def boxes_glb(placements: list[dict[str, Any]], path: Path, colors: list[tuple[int, int, int]] | None = None) -> Path:
    """One node and mesh per placement, named by its id, coloured boxes in world space (Y up)."""
    writer = _GLB()
    gltf: dict[str, Any] = {"asset": {"version": "2.0", "generator": "AssetStudio blockout"}, "scene": 0,
                            "scenes": [{"nodes": []}], "nodes": [], "meshes": [],
                            "bufferViews": writer.views, "accessors": writer.accessors}
    corners = box_corners(placements)
    for i, (p, c) in enumerate(zip(placements, corners)):
        pos, nor, idx = [], [], []
        for quad in _FACES:
            q = c[list(quad)]
            normal = np.cross(q[1] - q[0], q[2] - q[0])
            normal /= np.linalg.norm(normal) or 1.0
            if np.dot(normal, q.mean(0) - c.mean(0)) < 0:
                q, normal = q[::-1], -normal
            base = len(pos)
            pos.extend(q.tolist())
            nor.extend([normal.tolist()] * 4)
            idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        rgb = colors[i] if colors else _color(p["id"], i)
        material = writer.material(p["id"], color=np.array(rgb), metallic=0.0, roughness=0.8)
        prim = {"attributes": {"POSITION": writer.array(np.array(pos), "VEC3", True),
                               "NORMAL": writer.array(np.array(nor), "VEC3")},
                "indices": writer.array(np.array(idx, dtype=np.uint32), "SCALAR"), "material": material}
        gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]))
        gltf["nodes"].append({"name": p["id"], "mesh": i})
        gltf["meshes"].append({"name": p["id"], "primitives": [prim]})
    gltf["materials"] = writer.materials
    gltf["buffers"] = [{"byteLength": len(writer.data)}]
    path.parent.mkdir(parents=True, exist_ok=True)
    _save_glb(glb_file.Document(gltf, writer.data, True, []), path)
    return path


def _mean_colors(image: np.ndarray, polys: np.ndarray) -> list[tuple[int, int, int]]:
    h, w = image.shape[:2]
    out = []
    for i, poly in enumerate(polys):
        canvas = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(canvas, cv2.convexHull((poly * [w, h]).astype(np.int32)), 1)
        sel = canvas.astype(bool)
        out.append(tuple(int(v) for v in image[sel].mean(0)) if sel.any() else _color("", i))
    return out


def draw_overlay(image: Image.Image, camera: dict[str, Any], placements: list[dict[str, Any]],
                 mask: np.ndarray, path: Path) -> Path:
    """Concept with the boxes outlined, the mask outline in green and the box silhouette in red."""
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    polys = project_boxes(camera, placements)
    out = rgb.copy()
    sil = np.zeros((h, w), np.uint8)
    for i, poly in enumerate(polys):
        hull = cv2.convexHull((poly * [w, h]).astype(np.int32))
        cv2.fillConvexPoly(sil, hull, 1)
        col = tuple(int(v) for v in _color(placements[i]["id"], i))
        cv2.polylines(out, [hull], True, col, 1, cv2.LINE_AA)
    for box in (p.get("imageBox") for p in placements):
        if box:
            cv2.rectangle(out, (int(box[0] * w), int(box[1] * h)), (int(box[2] * w), int(box[3] * h)), (255, 255, 0), 1)
    big = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    for layer, col in ((big, (0, 200, 0)), (sil, (230, 30, 30))):
        contours, _ = cv2.findContours(layer, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.polylines(out, contours, True, col, 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(path)
    return path


# ---------------------------------------------------------------------------
# node, review, judge, apply, route
# ---------------------------------------------------------------------------

def _ctx() -> Any:
    return gates.context()


def placements_of(state: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    components = state.get("components") or {}
    for cid in state.get("order", components):
        comp = components.get(cid) or {}
        for p in comp.get("placements") or []:
            out.append({**p, "componentId": cid})
    return out


def _failures(state: dict[str, Any]) -> int:
    return sum(1 for h in state.get("history") or [] if h.get("node") == "blockout" and h.get("passed") is False)


def percentage(value: float) -> str:
    limit = THRESHOLDS["IOU_PASS"]
    shown = f"{value:.2%}"
    if value < limit and shown == f"{limit:.2%}":
        return "<" + shown
    return shown


def blockout(state: dict[str, Any]) -> dict[str, Any]:
    from . import drawing_hull

    ctx = _ctx()
    concept_context(state)
    out_dir = ctx.new_dir()
    if (state.get("blockout") or {}).get("pendingOutline"):
        return drawing_hull.measure(ctx, state, out_dir)
    placements = placements_of(state)
    concept = state.get("conceptPath")
    result: dict[str, Any] = {"glbPath": None, "overlayPath": None, "iou": None, "passed": None, "issues": []}
    if not placements or not concept or not Path(concept).is_file():
        result["issues"] = ["there is no concept image or no planned placement to compare"]
        if state.get("inputKind") in (*CONCEPT_INPUTS, "sheet"):
            raise Problem(422, tr("没有概念图或没有拆件，粗模没有和概念图比对"), code="WORKFLOW_LAYOUT_MISMATCH")
        ctx.doubt({"what": tr("没有概念图或没有拆件，粗模没有和概念图比对"), "nodeId": "blockout"})
        return {"blockout": result, "history": [{"node": "blockout", "passed": None}]}
    with Image.open(concept) as source:
        image = source.copy()
    raw, kind = outline_review.foreground(image, measurement=state.get("measurement"))
    result["foreground"] = outline_review.save_mask(state, raw, kind, image, out_dir)
    if state.get("measurement"):
        ctx.log(tr("在概念图的指定范围内测量主体轮廓：{region}", region=str(state["measurement"]["region"])),
                picture=Path(result["foreground"]["preview"]))
    mask, why = _validate_mask(raw)
    if mask is None:
        boxes_glb(placements, out_dir / "blockout.glb")
        result.update(glbPath=str(out_dir / "blockout.glb"), issues=[f"mask unusable: {why}"], maskError=why)
        ctx.doubt({"what": tr("概念图的背景没能分开，粗模的比例没有检查，请对照概念图看一眼"), "nodeId": "blockout"})
        return {"blockout": result, "history": [{"node": "blockout", "passed": None, "issues": result["issues"],
                                                 "foreground": result["foreground"]}]}
    hint = state.get("cameraHint")
    prior = (state.get("modulePlan") or {}).get("cameraPrior")
    if prior:
        hint = {**(hint or {}), "linePrior": prior}
    camera = estimate_camera(mask, placements, hint)
    update = {}
    if (state.get("modulePlan") and state.get("order") and state.get("targetLength")
            and state.get("inputKind") in CONCEPT_INPUTS and not any((state.get("built") or {}).values())
            and len(placements) >= 2 and sum(bool(p.get("imageBox")) for p in placements) >= 2):
        from . import layout_fit

        check = getattr(ctx, "check_cancelled", lambda: None)
        if (state.get("history") or [{}])[-1].get("decision") == "correct":
            # Keep the submitted proxies exactly. A fresh solve could undo
            # the correction or move an unrelated member.
            parts = {k: state["components"][k] for k in state["order"]}
            obs = layout_fit.Observation(mask)
            metrics = obs.measure(camera, placements)[0]
            fit = {"selected": "manual", "before": metrics, "after": metrics,
                   "blockers": layout_fit._blockers(parts, state["targetLength"], camera, metrics, obs)}
        else:
            parts, camera, fit = layout_fit.calibrate(state, mask, camera, check)
        result["layout"] = fit
        if fit["selected"] != "plan":
            update["components"] = parts
            state = {**state, **update}
            placements = placements_of(state)
        ctx.log(f"blockout {fit['selected']}: IoU {fit['before']['iou']:.3f} -> {fit['after']['iou']:.3f}, "
                f"landmark error {fit['before']['landmarks']:.3f} -> {fit['after']['landmarks']:.3f}")
    colors = _mean_colors(np.array(image.convert("RGB")), project_boxes(camera, placements))
    glb = boxes_glb(placements, out_dir / "blockout.glb", colors)
    overlay = draw_overlay(image, camera, placements, mask, out_dir / "overlay.png")
    deviations = part_deviations(camera, placements, visibility=bool(state.get("modulePlan")))
    issues = deviation_issues(deviations)
    if state.get("modulePlan"):
        result["occlusion"] = {
            r["id"]: [r["visibleFraction"], bool(r.get("visibleOnly"))]
            for r in deviations if "visibleFraction" in r
        }
    if state.get("targetLength"):
        from ...assembly_constraints import distant_bearings
        parts = {p["componentId"]: state["components"][p["componentId"]] for p in placements}
        result["structural"] = distant_bearings(parts, state["targetLength"])
        issues[:0] = result["structural"]
    result.update(outline_review.measure(state, mask, placements, deviations, camera, out_dir))
    local_issues = list(issues)
    if camera["iou"] < THRESHOLDS["IOU_PASS"]:
        issues.insert(0, f"the box silhouette matches the concept silhouette only {percentage(camera['iou'])} "
                         f"(needs {THRESHOLDS['IOU_PASS']:.2%})")
    if camera["ambiguous"]:
        poses = ", ".join(f"({c['azimuthDeg']:.1f}, {c['elevationDeg']:.1f}, {c['fovDeg']:.1f})"
                          for c in camera["candidates"])
        ctx.log(f"blockout camera is ambiguous (azimuth, elevation, field of view in degrees) {poses}")
    layout = result.get("layout")
    if layout:
        for blocker in layout["blockers"]:
            if blocker not in issues:
                issues.insert(0, blocker)
        # Keep the most prominent observations first, but require evidence
        # for every unresolved placement in the final mesh.
        bounds = {p["id"]: p["imageBox"] for p in placements if p.get("imageBox")}

        def impact(row):
            x0, y0, x1, y1 = bounds[row["id"]]
            return math.sqrt((x1-x0)*(y1-y0)) * min(
                1., row["shift"] + abs(math.log(row["ratio"])) + float(row.get("hidden", False))
            )

        layout["focus"] = [r["id"] for r in sorted(deviations, key=impact, reverse=True)
                           if deviation_issues([r])]
        if not layout["blockers"] and (not issues or _failures(state) >= 1):
            from . import surface_evidence

            try:
                accents = surface_evidence.observe(image, mask, camera, placements, check)
                if accents:
                    result["faceEvidence"] = accents
            except (ValueError, ArithmeticError, cv2.error) as exc:
                ctx.doubt({"nodeId": "blockout", "what": tr("表面测量失败：{reason}", reason=str(exc))})
    passed = not issues
    result.update(glbPath=str(glb), overlayPath=str(overlay), iou=camera["iou"], passed=passed, issues=issues,
                  ambiguous=camera["ambiguous"])
    public = {k: v for k, v in camera.items() if not k.startswith("_")}
    result["projection"] = public
    if drawing_hull.required(state, result, mask, placements, public):
        result.update(pendingOutline=drawing_hull.signature(public, placements), localIssues=local_issues, passed=None)
        ctx.log(tr("长方体无法确认真实轮廓，将用已核对的各件四视图按原镜头复测。"), picture=Path(result["differencePath"]))
    elif not passed and _failures(state) >= 1 and not layout and not result.get("structural"):
        ctx.doubt({"what": tr("粗模和概念图的比例仍对不上，已按现有拆件继续，请过目"), "tried": 1, "nodeId": "blockout"})
    attempt = {"node": "blockout", "passed": result["passed"], "iou": camera["iou"],
               "camera": {k: camera[k] for k in ("azimuthDeg", "elevationDeg", "fovDeg")},
               "foreground": result["foreground"], "box": result["box"], "issues": issues,
               "differencePath": result["differencePath"], "placements": result["placements"]}
    return {**update, "blockout": result, "camera": public, "history": [attempt]}


def placement_summary(layout):
    count = len(layout["placementFit"]["scaled"])
    if not count:
        return tr("已校准镜头和摆放，尺寸和四视图未变。")
    return tr("已校准镜头和摆放，等比缩放 {count} 个实例，沿用原四视图。", count=count)


def requires_drawing_evidence(block):
    return bool(block.get("builtDuringDrawings") or (block.get("layout") or {}).get("placementFit"))


def _awaiting_mesh(block):
    """Local box observations remain open for the real mesh. No structural failure can take this route."""
    return (requires_drawing_evidence(block) and bool((block.get("layout") or {}).get("focus"))
            and bool(block.get("hull")) and bool(block.get("verifyGeometry")) and block.get("passed") is False
            and not outline_review.requires_repair(block))


def review_blockout(state: dict[str, Any]) -> InterruptRequest | None:
    b = state.get("blockout") or {}
    if b.get("pendingOutline"):
        return None  # Ask once, when both measurements can be shown together.
    items = [{"id": "overlay", "label": tr("粗模叠在概念图上"), "imagePath": b.get("overlayPath") or "",
              "status": "pending" if b.get("passed") else "warning", "meta": {"iou": b.get("iou")}}]
    required = outline_review.requires_repair(b)
    history = state.get("history") or []
    corrected = len(history) >= 2 and history[-2].get("node") == "blockout" and history[-2].get("decision") == "correct"
    foreground = b.get("foreground")
    attempts = []
    if foreground:
        items.append({"id": "foreground", "label": tr("前景蒙版"), "imagePath": foreground["preview"]})
        for h in history:
            if h.get("node") != "blockout" or not h.get("differencePath"):
                continue
            before = h.get("beforeCalibration")
            for view, stage in ([(before, "before"), (h, "after")] if before else [(h, None)]):
                key = f"difference-{len(attempts)}"
                items.append({"id": key, "label": tr("投影差异"), "imagePath": view["differencePath"]})
                attempts.append({"id": key, "camera": view["camera"], "iou": view["iou"], "box": view["box"],
                                 "geometry": h.get("geometry"), "version": h["foreground"]["version"],
                                 **({"cameraFit": stage} if stage else {}),
                                 **({"placementFit": True} if h.get("placementFit") else {})})
    scope = foreground.get("measurement") if foreground else None
    summary = tr("轮廓重合度 {iou}，发现 {n} 处偏差", iou=percentage(b["iou"]) if b.get("iou") is not None else "—",
                 n=len(b.get("issues") or []))
    if (b.get("layout") or {}).get("placementFit"):
        summary += " · " + placement_summary(b["layout"])
    elif moved := (b.get("layout") or {}).get("previousCentres"):
        summary += " · " + tr("仅调整了 {n} 个实例的位置，保留原尺寸和已核准图纸。", n=len(moved))
    return {
        "kind": "gallery_review", "title": tr("粗模和概念图的比例对得上吗"),
        "personOnly": corrected or (required and (bool(b.get("maskError")) or _failures(state) >= 3)),
        "summary": summary,
        "items": items,
        "options": [*([{"action": "review", "label": tr("重新测量"), "style": "secondary"}] if foreground else []),
                    *([] if required else [{"action": "approve", "label": tr("继续"), "style": "primary"}]),
                    {"action": "replan", "label": tr("重新拆件"), "style": "secondary"},
                    {"action": "abort", "label": tr("放弃"), "style": "danger"}],
        "data": {"issues": b.get("issues") or [], "glbPath": b.get("glbPath"),
                 **({"referenceUrl": foreground["original"], "outline": {
                     "source": foreground["source"], "version": foreground["version"], "size": foreground["size"],
                     **({"measurement": {"source": scope["source"], "region": scope["region"]}} if scope else {}),
                     "attempts": attempts, "placements": b.get("placements", []), "limits": b.get("limits"),
                     "pendingGeometry": _awaiting_mesh(b),
                 }} if foreground else {})},
    }


def judge_blockout(state: dict[str, Any]) -> ResumeDecision:
    b = state.get("blockout") or {}
    if b.get("pendingOutline"):
        return {"action": "review"}
    if _awaiting_mesh(b):
        # The independent silhouette passed. Compare the remaining local box
        # discrepancies to actual mesh projections before any placement replan.
        return {"action": "fallback"}
    if b.get("passed") is False and b.get("hull") and b.get("verifyGeometry") and b.get("layout"):
        # Do not dispatch a placement correction that cannot move any frame.
        from ... import assembly_alignment
        parts = {cid: state["components"][cid] for cid in state["order"]}
        spec = assembly_alignment.rules(parts)
        fixed = assembly_alignment.fixed_poses(spec)
        poses = {p["id"]: p for c in parts.values() for p in c["placements"]}
        if poses and fixed == poses.keys():
            if outline_review.requires_repair(b):
                raise Problem(422, tr("安装约束已锁定全部位置，程序校准后仍未通过。请检查前景蒙版或修改装配约束。{issue}",
                                      issue=" / ".join(b["layout"].get("blockers") or b["issues"])),
                              code="WORKFLOW_LAYOUT_MISMATCH")
            # Only local projection discrepancies remain. Keep the failed
            # measurement and all affected IDs for actual mesh verification.
            return {"action": "fallback"}
    if b.get("structural") and not b.get("layout") and _failures(state) < 3:
        return {"action": "replan"}
    if b.get("passed") is False and _failures(state) == 1:
        # The measured issues already sit in state["blockout"]; a note here would read as the person's wish.
        return {"action": "replan"}
    if b.get("passed") is False and b.get("layout"):
        if b["layout"]["blockers"]:
            if _failures(state) < 3:
                return {"action": "replan"}
            raise Problem(422, tr("白模连续校正后仍有结构错误，已在精模前停止。{issue}",
                                  issue=b["layout"]["blockers"][0]), code="WORKFLOW_LAYOUT_MISMATCH")
        return {"action": "fallback"}
    return {"action": "approve"}


def apply_blockout(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any] | None:
    if (state.get("blockout") or {}).get("pendingOutline"):
        if decision.get("action") != "review":
            raise Problem(422, tr("四视图轮廓复测尚未完成"), code="WORKFLOW_LAYOUT_MISMATCH")
        return None
    if decision.get("action") == "review":
        return outline_review.correct(state, decision, _ctx())
    b = state.get("blockout") or {}
    if decision.get("action") not in ("replan", "fallback", "approve"):
        raise Problem(422, tr("任务参数无效"))
    if decision.get("action") != "replan" and outline_review.requires_repair(b):
        raise Problem(422, tr("粗模校正无效：{reason}", reason=" / ".join(b["issues"])), code="WORKFLOW_LAYOUT_MISMATCH")
    if decision.get("action") == "fallback" and (state.get("blockout") or {}).get("layout"):
        _ctx().doubt({"what": tr("白模仍有局部投影偏差，已转交整机按真实轮廓复核"),
                      "tried": _failures(state), "nodeId": "blockout"})
        return {"blockout": {**state["blockout"], "verifyGeometry": True}, "layoutPrior": None,
                "history": [{"node": "blockout", "decision": "verify_geometry"}]}
    if decision.get("action") != "replan":
        return {"layoutPrior": None} if state.get("layoutPrior") else None
    # The measured deviations reach the planner through state["blockout"]["issues"]; only a person's note is
    # passed on as their wish.
    update: dict[str, Any] = {"planRound": int(state.get("planRound") or 0) + 1,
                              "history": [{"node": "blockout", "decision": "replan"}]}
    if decision.get("sourceChannel") != "autopilot" and (words := gates.in_words(decision)):
        update["planFeedback"] = words
    if decision.get("sourceChannel") == "autopilot" and (state.get("blockout") or {}).get("layout"):
        update["layoutPrior"] = {"order": state["order"], "length": state["targetLength"],
                                 "components": {k: state["components"][k] for k in state["order"]},
                                 "camera": state["camera"]}
        alternative = state["blockout"]["layout"].get("alternative")
        if alternative:
            update["layoutPrior"]["alternative"] = alternative
    return update


def route_blockout(state: dict[str, Any]) -> str | None:
    for entry in reversed(state.get("history") or []):
        if entry.get("node") == "blockout":
            if entry.get("decision") == "correct":
                return "blockout"
            if entry.get("decision") == "replan":
                return "split"
            break
    measured = state.get("blockout") or {}
    if measured.get("builtDuringDrawings"):
        if (measured.get("pendingOutline") or not measured.get("hull") or not measured.get("verifyGeometry")
                or outline_review.requires_repair(measured)):
            raise Problem(422, tr("四视图轮廓复测尚未完成"), code="WORKFLOW_LAYOUT_MISMATCH")
        return "wait_views"
    return None
