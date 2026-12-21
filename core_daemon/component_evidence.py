"""Flag whole-object leakage, repeated projections and component placement distortion."""

from itertools import combinations

import numpy as np

_VIEW_LABELS = {"iso": "斜视图", "front": "正视图", "right": "右视图", "top": "俯视图"}


def _signature(view):
    import cv2

    rgb, mask = view
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros((128, 128, 4), np.uint8)
    h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
    clip = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    dims = tuple(max(1, round(v * 128 / max(h, w))) for v in (w, h))
    pixel = cv2.resize(
        np.dstack([rgb[clip], mask[clip].astype(np.uint8) * 255]), dims, interpolation=cv2.INTER_AREA
    )
    x, y = (128 - dims[0]) // 2, (128 - dims[1]) // 2
    out = np.zeros((128, 128, 4), np.uint8)
    out[y : y + dims[1], x : x + dims[0]] = pixel
    return out


def _match(a, b):
    ma, mb = a[:, :, 3] > 127, b[:, :, 3] > 127
    common = ma & mb
    if not common.any():
        return [0, 0]
    diff = np.mean(np.abs(a[common, :3].astype(float) - b[common, :3]))
    return [round(float(common.sum() / (ma | mb).sum()), 3), round(float(diff), 2)]


def _view_features(signature):
    """Compare large colour regions without bleeding the background into thin edges."""
    import cv2

    mask = signature[:, :, 3] > 127
    weighted = signature.astype(np.float32)
    weighted[:, :, :3] *= mask[:, :, None]
    weighted[:, :, 3] = mask
    blurred = cv2.GaussianBlur(weighted, (11, 11), 2)
    color = blurred[:, :, :3] / np.maximum(blurred[:, :, 3:], 1e-6)
    # A model can draw one projection at a slightly different aspect ratio.
    # Keep the original IoU and also test the shape at a common bounding box.
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    shape = cv2.resize(mask[y : y + h, x : x + w].astype(np.float32), (128, 128)) > 0.5
    return color, shape


def _similar_views(signatures):
    features = {key: _view_features(sig) for key, sig in signatures.items() if (sig[:, :, 3] > 127).any()}
    pairs = []
    for first, second in combinations(features, 2):
        a, b = signatures[first], signatures[second]
        color, shape = features[first]
        other_color, other_shape = features[second]
        candidates = []
        for turns in range(4):
            rotated = np.rot90(b, turns)
            iou, error = _match(a, rotated)
            if iou < 0.60 or error > 45:
                continue
            outline = np.rot90(other_shape, turns)
            fit = (shape & outline).sum() / (shape | outline).sum()
            common = (a[:, :, 3] > 127) & (rotated[:, :, 3] > 127)
            diff = np.abs(color[common] - np.rot90(other_color, turns)[common]).mean()
            # Require matching internal colour blocks as well as outline.
            # Symmetric objects can legitimately match. This is advisory only.
            if fit >= 0.80 and diff <= 20:
                candidates.append(
                    {
                        "views": [first, second],
                        "rotateSecondCCW": turns * 90,
                        "silhouetteIoU": iou,
                        "normalizedShapeIoU": round(float(fit), 3),
                        "meanRgbError": error,
                        "coarseRgbError": round(float(diff), 2),
                    }
                )
        if candidates:
            pairs.append(min(candidates, key=lambda c: (c["coarseRgbError"], -c["silhouetteIoU"])))
    return pairs


def _shared_layout(original, generated):
    """Look for the same distributed landmarks despite scale, shading or shadows.

    A small recurring feature on the isolated part is expected. Require a
    common transform spanning both foregrounds before flagging a projection.
    """
    import cv2

    detector = cv2.SIFT_create(nfeatures=500)
    features = []
    for rgb, mask in (original, generated):
        if mask.sum() < 1024:
            return None
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        if max(h, w) > 900:
            scale = 900 / max(h, w)
            dims = max(1, round(w * scale)), max(1, round(h * scale))
            gray = cv2.resize(gray, dims, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask.astype(np.uint8), dims, interpolation=cv2.INTER_NEAREST)
        keys, desc = detector.detectAndCompute(gray, mask.astype(np.uint8))
        if desc is None or len(keys) < 18:
            return None
        features.append((np.float32([k.pt for k in keys]), desc, np.count_nonzero(mask)))
    (a, da, area_a), (b, db, area_b) = features
    pairs = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.72 * n.distance]
    if len(pairs) < 18:
        return None
    x = a[[m.queryIdx for m in pairs]]
    y = b[[m.trainIdx for m in pairs]]
    transform, inliers = cv2.estimateAffinePartial2D(x, y, ransacReprojThreshold=4)
    if transform is None or inliers.sum() < max(18, len(pairs) * 0.45):
        return None
    keep = inliers.ravel().astype(bool)
    coverage = min(
        cv2.contourArea(cv2.convexHull(x[keep])) / area_a,
        cv2.contourArea(cv2.convexHull(y[keep])) / area_b,
    )
    if coverage < 0.32:
        return None
    return {"sharedLandmarks": int(keep.sum()), "landmarkSpan": round(coverage, 3)}


def isolation(source, tiles):
    matches = {}
    signatures = {key: _signature(tile) for key, tile in tiles.items()}
    for key in tiles.keys() & source.keys():
        iou, error = _match(_signature(source[key]), signatures[key])
        matches[key] = {"silhouetteIoU": iou, "meanRgbError": error}
    # A partial redraw often preserves an entire neighbouring projection.
    # Require similar colour as well as outline, particularly on simple solids.
    similar = [
        k
        for k, v in matches.items()
        if (v["silhouetteIoU"] >= 0.80 and v["meanRgbError"] <= 20)
        or (v["silhouetteIoU"] >= 0.85 and v["meanRgbError"] <= 25)
    ]
    for key, comparison in matches.items():
        if key in similar and key != "iso":
            continue
        layout = _shared_layout(source[key], tiles[key])
        if layout:
            comparison.update(layout)
            if key not in similar:
                similar.append(key)
    ratios = {}
    for key, (_, mask) in tiles.items():
        y, x = np.nonzero(mask)
        if len(x):
            ratios[key] = round(float((np.ptp(x) + 1) / (np.ptp(y) + 1)), 4)
    return {
        "wholeViewMatches": sorted(similar),
        "comparison": matches,
        "aspect": ratios,
        "similarViewPairs": _similar_views(signatures),
    }


def placement_warnings(item):
    check = item["check"]
    evidence = check.get("isolation", {})
    matches = evidence.get("wholeViewMatches")
    warnings = []
    if matches:
        warnings.append(f"与整机原图高度相似的视角 {', '.join(matches)}，请核对是否混入其他组件。")
    for pair in evidence.get("similarViewPairs", []):
        first, second = (_VIEW_LABELS.get(key, key) for key in pair["views"])
        angle = pair["rotateSecondCCW"]
        rotation = {0: "", 90: "逆时针旋转 90° 后", 180: "旋转 180° 后", 270: "顺时针旋转 90° 后"}[angle]
        warnings.append(f"组件视角疑似重复，{second}{rotation}与{first}高度相似。请核对方向或确认结构对称。")
    if "sizeYUp" in item:
        x, y, z = item["sizeYUp"]
        expected = {"top": z / x, "right": z / y, "front": x / y}
        ratios = evidence.get("aspect", {})
        check["placementStretch"] = {
            k: round(float(max(v / ratios[k], ratios[k] / v)), 2)
            for k, v in expected.items()
            if ratios.get(k)
        }
        bad = [k for k, v in check["placementStretch"].items() if v > 1.55]
        if bad:
            warnings.append(
                f"参考与装配尺寸的宽高比偏差超过 1.55 倍（{', '.join(bad)}），请核对方向、串件和尺寸。"
            )
    return warnings
