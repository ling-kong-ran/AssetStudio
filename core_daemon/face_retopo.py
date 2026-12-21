"""Detect landmarks outside Blender, where the MediaPipe native runtime is installed."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

# Ordered contours, in the subject's anatomical left/right convention.
LANDMARKS = {
    "left_eye": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "right_eye": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "outer_lip": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
    "inner_lip": [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95],
    "left_brow": [336, 296, 334, 293, 300], "right_brow": [70, 63, 105, 66, 107],
    "nose_bridge": [168, 6, 197, 195, 5, 4], "nose_tip": [1], "nose_wings": [98, 97, 2, 326, 327],
    "face_oval": [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
                  379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
                  234, 127, 162, 21, 54, 103, 67, 109],
    "cheekbones": [234, 454], "jawline": [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397],
    "chin": [152], "forehead": [10],
}


def _align_colored_eyes(image, points):
    """Refine bilateral stylized eye highlights while retaining the raw FaceMesh guide."""
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    size = np.array([width, height])
    xy = np.array(points) * size
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    proposals = []
    for key in ("right_eye", "left_eye"):
        ring = xy[LANDMARKS[key]]
        center = ring.mean(0)
        span = np.ptp(ring[:,0])
        if span < 4:
            return None
        x,y = np.maximum(0, np.floor(center - .82*span).astype(int))
        xx,yy = np.minimum(size, np.ceil(center + .82*span).astype(int))
        roi = hsv[y:yy,x:xx]
        if not roi.size:
            return None
        # Only accept a small saturated highlight with substantial local luminance contrast.
        mask = (roi[:,:,1] > 65) & (roi[:,:,2] > max(30, np.median(roi[:,:,2])+22))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        candidates = []
        for i in range(1,count):
            area = stats[i,cv2.CC_STAT_AREA]
            offset = centroids[i]+[x,y]-center
            if .018*span**2 < area < .4*span**2 and np.linalg.norm(offset) < .7*span:
                pixels = roi[labels==i]
                candidates.append((pixels[:,2].mean(), offset, np.median(pixels[:,0]), span))
        if not candidates:
            return None
        proposals.append(max(candidates,key=lambda p:p[0]))
    (_, a, hue_a, span_a), (_, b, hue_b, span_b) = proposals
    hue_diff = abs(hue_a-hue_b)
    if min(hue_diff,180-hue_diff)>10 or abs(a[1]/span_a-b[1]/span_b)>.32:
        return None
    corrected = xy.copy()
    for key, (_,offset,_,_) in zip(("right_eye","left_eye"),proposals):
        corrected[LANDMARKS[key]] += offset
    return (corrected/size).tolist()


def _detect_views(folder, cameras):
    import cv2
    import mediapipe as mp
    import numpy as np

    best = {"detected": False, "reason": "No face detected in either orthographic head view"}
    # FaceMesh exposes coordinates only. BlazeFace supplies a detector confidence for view ranking.
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=.3) as mesh, \
            mp.solutions.face_detection.FaceDetection(min_detection_confidence=.3) as detector:
        for view, camera in cameras.items():
            img = cv2.imread(str(folder / (view + ".png")))
            if img is None:
                continue
            for enhanced in (False, True):
                if enhanced:
                    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                    lab[:, :, 0] = cv2.createCLAHE(2.5, (8, 8)).apply(lab[:, :, 0])
                    img = cv2.LUT(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR),
                                  (255 * (np.arange(256) / 255) ** .65).astype("uint8"))
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                faces = mesh.process(rgb).multi_face_landmarks
                if not faces:
                    continue
                points = [[p.x, p.y] for p in faces[0].landmark[:468]]
                if len(points) != 468 or not np.isfinite(points).all():
                    continue
                detections = detector.process(rgb).detections or []
                score = max((float(d.score[0]) for d in detections), default=0.)
                if not best["detected"] or score > best["confidence"]:
                    coords = np.array(points)
                    best = dict(detected=True, view=view, camera=camera, confidence=score,
                                enhanced=enhanced, bbox_uv=[coords.min(0).tolist(), coords.max(0).tolist()],
                                landmarks_uv={"all": points, **{k: [points[i] for i in indices]
                                              for k, indices in LANDMARKS.items()}})
                    refined = _align_colored_eyes(cv2.imread(str(folder / (view + ".png"))), points)
                    if refined is not None:
                        best["fit_landmarks_uv"] = refined
                break
    return best


def detect_face_landmarks_for_glb(
    glb_path: Path,
    work_dir: Path,
    *,
    blender_exe: Path | None = None,
    head_bone: str | None = None,
    neck_bone: str | None = None,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> dict[str, Any]:
    from . import motion_edit
    from .production import find_blender_executable, find_bridge_script
    from .store import Problem

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    eff_head = (head_bone or "").strip() or None
    eff_neck = (neck_bone or "").strip() or None
    if eff_head is None and Path(glb_path).is_file():
        doc = motion_edit._load_glb(glb_path)
        resolved = motion_edit.resolve_rig_map(
            doc.gltf,
            store=store,
            asset_id=asset_id,
            rig_profile=rig_profile,
            skeleton_standard=skeleton_standard,
            required_slots=("head",),
        )
        nodes = doc.gltf.get("nodes", [])
        eff_head = str(nodes[resolved.slot_map["head"]].get("name") or "")
        if "neck" in resolved.slot_map:
            eff_neck = str(nodes[resolved.slot_map["neck"]].get("name") or "") or None
        if not eff_head:
            motion_edit.raise_rig_map_required(asset_id, ["head"])

    try:
        if not eff_head:
            raise FileNotFoundError(f"GLB file not found: {glb_path}")
        helper = find_bridge_script("blender_refine.py").with_name("blender_face_views.py")
        cli_args = [str(Path(glb_path).resolve()), str(work_dir), eff_head]
        if eff_neck:
            cli_args.append(eff_neck)
        proc = subprocess.run([str(blender_exe or find_blender_executable()), "--background",
                               "--factory-startup", "--python-exit-code", "1", "--python", str(helper),
                               "--", *cli_args],
                              capture_output=True, timeout=150, cwd=work_dir)
        if proc.returncode:
            raise RuntimeError((proc.stderr or proc.stdout)[-700:].decode(errors="replace"))
        cameras = json.loads((work_dir / "face_cameras.json").read_text(encoding="utf8"))
        guide = _detect_views(work_dir, cameras)
    except Problem:
        raise
    except Exception as exc:
        # Optional face-guide pass: failure reason is persisted to face_guide.json and surfaced in report["limitations"].
        guide = {"detected": False, "reason": f"Face guide unavailable ({type(exc).__name__}): {exc}"}
    (work_dir / "face_guide.json").write_text(json.dumps(guide, allow_nan=False), encoding="utf8")
    return guide
