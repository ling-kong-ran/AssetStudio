"""Check measured poses before interpolation, then estimate support in a fixed camera.

Times are seconds. All diagnostics refer to the sampled *input*, even when the
export clips empty leading/trailing samples. No media or local paths go in extras.
"""
from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

from .i18n import tr


class InsufficientPoseError(ValueError):
    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report or {}


# Fingers, gaze, ears and shoe tips are often hidden even in a useful clip.
# Judge a limb by its measured chain to wrist/ankle, never by synthesized keys.
CHAINS = {
    "leftArm": ("LeftUpperArm", "LeftLowerArm"),
    "rightArm": ("RightUpperArm", "RightLowerArm"),
    "leftLeg": ("LeftUpperLeg", "LeftLowerLeg"),
    "rightLeg": ("RightUpperLeg", "RightLowerLeg"),
}
SOURCE_VERSION = "full-body-v1"


def _gaps(known: np.ndarray, stamps: np.ndarray, lo: int, hi: int) -> list[dict[str, float | int]]:
    mask = np.r_[False, ~known[lo:hi], False]
    runs = np.flatnonzero(mask[1:] != mask[:-1]).reshape(-1, 2) + lo
    return [{"first": int(a), "count": int(b-a), "seconds": round(float(stamps[b]-stamps[a]), 4)}
            for a, b in runs]


def assess(times: list[float], frames: list[dict | None], confidence: list[float], *,
           source_fps: float, limited: bool, foot_lock: bool,
           engine: str = "mediapipe-pose", correction: str = "relative-hips") -> tuple[int, int, dict[str, Any]]:
    if len(times) != len(frames) or len(frames) != len(confidence):
        raise ValueError("pose samples and timestamps disagree")
    t = np.asarray(times, dtype=np.float64)
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("pose timestamps must increase")
    observed = np.asarray([f is not None for f in frames], dtype=bool)
    valid = np.flatnonzero(observed)
    n = len(frames)
    lo = int(valid[0]) if len(valid) else 0
    hi = int(valid[-1])+1 if len(valid) else n
    step = float(np.median(np.diff(t))) if n > 1 else 1 / source_fps
    stamps = np.r_[t, (t[-1] if n else 0.)+step]
    sample = {
        label: np.asarray([bool(f) and all(f.get(j) is not None for j in chain) for f in frames], dtype=bool)
        for label, chain in CHAINS.items()
    }
    both_legs = sample["leftLeg"] & sample["rightLeg"]
    usable = both_legs & (sample["leftArm"] | sample["rightArm"])
    spans = _gaps(observed, stamps, lo, hi)
    def coverage(mask):
        return round(float(mask.sum())/max(1,n), 4)
    def longest(gaps):
        return max((span["seconds"] for span in gaps), default=0.)
    limbs = {k: coverage(v) for k, v in sample.items()}
    gaps = {k: longest(_gaps(v, stamps, lo, hi)) for k, v in sample.items()}
    report = {
        "version": SOURCE_VERSION, "engine": engine, "sampledFrames": n,
        "sourceFps": round(source_fps, 5), "validFrames": int(len(valid)), "coverage": coverage(observed),
        "bodyCoverage": coverage(usable), "chainCoverage": limbs, "chainMaxGapSeconds": gaps,
        "longestGapSeconds": longest(spans), "interpolatedFrames": int(hi-lo-len(valid)),
        "gaps": spans, "trimStartFrames": lo, "trimEndFrames": n-hi,
        "correction": correction, "footLock": foot_lock, "limitReached": limited,
        "torsoConfidence": [int(round(x*100)) if observed[i] else 0 for i, x in enumerate(confidence)],
        "sampleSeconds": [round(float(x), 5) for x in t],
    }
    blockers = []
    if len(valid) < 6 or report["coverage"] < .65 or not n or t[hi-1]-t[lo] < .18:
        blockers.append("sparse_pose")
    # Include jumps in the presentation timestamps without any missing pose samples.
    if longest(spans) > .35 or (hi-lo > 1 and np.max(np.diff(t[lo:hi])) > .40):
        blockers.append("long_gap")
    if report["bodyCoverage"] < .55 or min(limbs.values()) < .5:
        blockers.append("limb_coverage")
    if max(gaps.values()) > .6:
        blockers.append("limb_gap")
    report["blockers"] = blockers
    if blockers:
        reason = tr("视频中未检测到可靠的人体姿态，有效人体帧不足")
        raise InsufficientPoseError(f"{reason} ({len(valid)}/{n}, {', '.join(blockers)})", report)
    return lo, hi, report


def screen_support(result: Any) -> tuple[float, float, float, float] | None:
    """Shoe bottoms, hip centre and projected torso length in normalized screen Y."""
    marks = getattr(getattr(result, "pose_landmarks", None), "landmark", ())
    if len(marks) < 33:
        return None
    def y(idx):
        p = marks[idx]
        if getattr(p, "visibility", 0.) >= .4 and .0 < p.x < 1. and .0 < p.y < 1.:
            return p.y
        return None
    shoes = [max((v for j in side if (v := y(j)) is not None),default=0.) for side in ((29,31),(30,32))]
    if min(shoes) <= 0 or any(y(i) is None for i in (11,12,23,24)):
        return None
    hips = (marks[23].y+marks[24].y)/2
    return shoes[0], shoes[1], hips, hips-(marks[11].y+marks[12].y)/2


def flight_height(times: np.ndarray, support: list[tuple | None]) -> np.ndarray:
    """Conservative jump hint for a fixed view. Require visible takeoff *and* landing.

    A bending knee, a single raised foot, a crop, or a camera zoom cannot by
    itself unlock both feet. Absolute world translation remains unobservable.
    """
    out = np.zeros(len(times), dtype=np.float64)
    markers = np.array([s if s else (np.nan,)*4 for s in support], dtype=np.float64)
    seen = np.isfinite(markers).all(axis=1)
    if seen.sum() < max(6, .65*len(times)):
        return out
    torso = np.median(markers[seen,3])
    if torso < .07 or np.quantile(np.abs(markers[seen,3]-torso),.75) > .22*torso:
        return out
    soles = markers[:,:2].max(axis=1)
    floor = np.quantile(soles[seen], .84)
    grounded = seen & (soles >= floor-.11*torso)
    if grounded.sum() < 4:
        return out
    hip = np.median(markers[grounded,2])
    lift = floor-soles
    moving = seen & (lift > .13*torso) & (markers[:,2] < hip-.04*torso)
    edges = np.flatnonzero(np.diff(np.r_[False, moving, False])).reshape(-1,2)
    for a, b in edges:
        if a == 0 or b >= len(times) or b-a < 2 or not .09 <= times[b]-times[a-1] <= 1.5:
            continue
        before = grounded & (times < times[a]) & (times >= times[a]-.27)
        after = grounded & (times >= times[b]) & (times <= times[b]+.27)
        if not before.any() or not after.any() or np.max(lift[a:b]) < .24*torso:
            continue
        out[a:b] = np.clip((lift[a:b]-.065*torso)*.44/torso,0.,.95)
    return out


def video_quality(blob: bytes) -> dict[str, Any] | None:
    """Read a studio clip's embedded optional sourceQuality report from GLB asset.extras."""
    if len(blob) < 20 or blob[:4] != b"glTF" or blob[16:20] != b"JSON":
        return None
    size, = struct.unpack_from("<I", blob, 12)
    if size > min(len(blob) - 20, 4 * 1024 * 1024):
        return None
    doc = json.loads(blob[20:20 + size])
    asset = doc.get("asset") if isinstance(doc, dict) else None
    extras = asset.get("extras") if isinstance(asset, dict) else None
    report = extras.get("sourceQuality") if isinstance(extras, dict) else None
    return report if isinstance(report, dict) else None


def quality_summary(blob: bytes) -> dict[str, Any]:
    report = video_quality(blob)
    if not report:
        return {}
    return {"sourceQuality": {k:v for k,v in report.items()
                              if k not in ("sampleSeconds", "gaps", "torsoConfidence", "supportFrames")}}


# ---------------------------------------------------------------------------
# Pure-kinematic physical quality metrics (foot skating, ground penetration,
# joint angular velocity spikes, root traversal continuity)
# ---------------------------------------------------------------------------


def _q_rot_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) v by xyzw unit quaternion(s) q."""
    qv = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _q_mul_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def _compute_angular_velocity_stats(
    times: np.ndarray,
    quats: dict[str, np.ndarray],
    spike_deg_per_sec: float,
) -> dict[str, Any]:
    if len(times) < 2 or not quats:
        return {
            "maxAngularVelocityDegPerSec": 0.0,
            "p95AngularVelocityDegPerSec": 0.0,
            "worstJoint": None,
            "angularSpikeFrames": [],
            "angularSpikeCount": 0,
        }
    dts = np.maximum(np.diff(times), 1e-4)
    all_speeds: list[np.ndarray] = []
    worst_joint: str | None = None
    worst_speed = 0.0
    spike_frames: set[int] = set()

    for joint, raw_q in quats.items():
        arr = np.asarray(raw_q, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != len(times) or arr.shape[1] != 4:
            continue
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        q = arr / np.maximum(norms, 1e-8)
        dots = np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0.0, 1.0)
        angles_deg = np.degrees(2.0 * np.arccos(dots))
        speeds = angles_deg / dts
        all_speeds.append(speeds)
        j_max = float(speeds.max()) if len(speeds) else 0.0
        if j_max > worst_speed:
            worst_speed = j_max
            worst_joint = joint
        for idx in np.flatnonzero(speeds > spike_deg_per_sec):
            spike_frames.add(int(idx + 1))

    if not all_speeds:
        return {
            "maxAngularVelocityDegPerSec": 0.0,
            "p95AngularVelocityDegPerSec": 0.0,
            "worstJoint": None,
            "angularSpikeFrames": [],
            "angularSpikeCount": 0,
        }
    stacked = np.concatenate(all_speeds)
    sorted_spikes = sorted(spike_frames)
    return {
        "maxAngularVelocityDegPerSec": round(float(worst_speed), 2),
        "p95AngularVelocityDegPerSec": round(float(np.quantile(stacked, 0.95)), 2),
        "worstJoint": worst_joint,
        "angularSpikeFrames": sorted_spikes[:32],
        "angularSpikeCount": len(sorted_spikes),
    }


def _compute_foot_and_root_metrics(
    times: np.ndarray,
    roots: np.ndarray | None,
    foot_positions: dict[str, np.ndarray],
    *,
    floor_y: float,
    sole_offset: float,
    contact_height_eps: float,
    skating_speed_mps: float,
) -> dict[str, Any]:
    n = len(times)
    dts = np.maximum(np.diff(times), 1e-4) if n >= 2 else np.array([], dtype=np.float64)

    max_skating = 0.0
    stance_speeds: list[float] = []
    total_slip = 0.0
    skating_frames: set[int] = set()

    max_pen = 0.0
    pen_depths: list[float] = []
    pen_frames: set[int] = set()

    for _, pos in foot_positions.items():
        if pos.shape != (n, 3):
            continue
        sole_y = pos[:, 1] - sole_offset
        pen = np.maximum(0.0, floor_y - sole_y)
        if len(pen):
            max_pen = max(max_pen, float(pen.max()))
            for idx in np.flatnonzero(pen > 0.005):
                pen_frames.add(int(idx))
                pen_depths.append(float(pen[idx]))

        if n >= 2:
            stance = sole_y <= (floor_y + contact_height_eps)
            both_stance = stance[1:] & stance[:-1]
            dxz = np.linalg.norm(pos[1:, [0, 2]] - pos[:-1, [0, 2]], axis=1)
            vxz = dxz / dts
            for idx in np.flatnonzero(both_stance):
                spd = float(vxz[idx])
                stance_speeds.append(spd)
                if spd > max_skating:
                    max_skating = spd
                if spd > skating_speed_mps:
                    total_slip += float(dxz[idx])
                    skating_frames.add(int(idx + 1))

    root_disp = 0.0
    max_root_jump = 0.0
    if roots is not None and len(roots) >= 2:
        root_disp = float(np.linalg.norm(roots[-1, [0, 2]] - roots[0, [0, 2]]))
        step_dists = np.linalg.norm(np.diff(roots, axis=0), axis=1)
        max_root_jump = float(step_dists.max()) if len(step_dists) else 0.0

    sorted_skate = sorted(skating_frames)
    sorted_pen = sorted(pen_frames)
    return {
        "maxFootSkatingMps": round(float(max_skating), 4),
        "meanFootSkatingMps": round(float(np.mean(stance_speeds)) if stance_speeds else 0.0, 4),
        "totalFootSlipMeters": round(float(total_slip), 4),
        "skatingFrames": sorted_skate[:32],
        "skatingFrameCount": len(sorted_skate),
        "maxGroundPenetrationMeters": round(float(max_pen), 4),
        "meanGroundPenetrationMeters": round(float(np.mean(pen_depths)) if pen_depths else 0.0, 4),
        "penetrationFrames": sorted_pen[:32],
        "penetrationFrameCount": len(sorted_pen),
        "rootHorizontalDisplacementMeters": round(float(root_disp), 4),
        "maxRootStepMeters": round(float(max_root_jump), 4),
    }


def evaluate_kinematics(
    times: np.ndarray | list[float],
    roots: np.ndarray,
    quats: dict[str, np.ndarray],
    *,
    joints: dict[str, dict[str, Any]] | None = None,
    floor_y: float = 0.0,
    sole_offset: float | None = None,
    contact_height_eps: float = 0.05,
    skating_speed_mps: float = 0.15,
    spike_deg_per_sec: float = 720.0,
) -> dict[str, Any]:
    """Compute physical kinematics metrics on canonical skeleton trajectories."""
    from . import motion_engine

    t_arr = np.asarray(times, dtype=np.float64).reshape(-1)
    r_arr = np.asarray(roots, dtype=np.float64).reshape(-1, 3)
    n = len(t_arr)
    joint_spec = joints or motion_engine.JOINTS
    eff_sole = motion_engine._FOOT_SOLE_H if sole_offset is None else float(sole_offset)

    # Vectorized FK for foot joints
    world_pos: dict[str, np.ndarray] = {}
    world_rot: dict[str, np.ndarray] = {}
    q_id = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n, 1))
    for j in ("Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot"):
        if j not in joint_spec:
            continue
        p = joint_spec[j]["parent"]
        qj = np.asarray(quats.get(j, q_id), dtype=np.float64)
        if qj.shape != (n, 4):
            qj = q_id
        if p is None:
            world_pos[j] = r_arr
            world_rot[j] = qj
        else:
            off = np.broadcast_to(np.asarray(joint_spec[j]["offset"], dtype=np.float64), (n, 3))
            world_pos[j] = world_pos[p] + _q_rot_batch(world_rot[p], off)
            world_rot[j] = _q_mul_batch(world_rot[p], qj)

    feet: dict[str, np.ndarray] = {}
    for fk in ("LeftFoot", "RightFoot"):
        if fk in world_pos:
            feet[fk] = world_pos[fk]

    foot_root = _compute_foot_and_root_metrics(
        t_arr,
        r_arr,
        feet,
        floor_y=floor_y,
        sole_offset=eff_sole,
        contact_height_eps=contact_height_eps,
        skating_speed_mps=skating_speed_mps,
    )
    ang = _compute_angular_velocity_stats(t_arr, quats, spike_deg_per_sec)
    return {**foot_root, **ang, "frameCount": int(n)}


def evaluate_glb_kinematics(
    glb_or_path: Any,
    *,
    clip_index: int = 0,
    fps: float = 30.0,
    floor_y: float | None = None,
    contact_height_eps: float = 0.05,
    skating_speed_mps: float = 0.15,
    spike_deg_per_sec: float = 720.0,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> dict[str, Any]:
    """Compute physical kinematics metrics directly on any rigged or skeleton GLB."""
    from . import motion_edit

    doc = glb_or_path if isinstance(glb_or_path, motion_edit._GLBDocument) else motion_edit._load_glb(glb_or_path)
    anims = doc.gltf.get("animations") or []
    if not anims:
        return {
            "frameCount": 0,
            "maxFootSkatingMps": 0.0,
            "meanFootSkatingMps": 0.0,
            "totalFootSlipMeters": 0.0,
            "skatingFrames": [],
            "skatingFrameCount": 0,
            "maxGroundPenetrationMeters": 0.0,
            "meanGroundPenetrationMeters": 0.0,
            "penetrationFrames": [],
            "penetrationFrameCount": 0,
            "rootHorizontalDisplacementMeters": 0.0,
            "maxRootStepMeters": 0.0,
            "maxAngularVelocityDegPerSec": 0.0,
            "p95AngularVelocityDegPerSec": 0.0,
            "worstJoint": None,
            "angularSpikeFrames": [],
            "angularSpikeCount": 0,
        }

    clip = motion_edit._SampledClip(
        doc,
        clip_index=clip_index,
        fps=fps,
        store=store,
        asset_id=asset_id,
        rig_profile=rig_profile,
        bone_map=bone_map,
        skeleton_standard=skeleton_standard,
        allow_empty=False,
    )
    world = clip.world()

    # Identify foot/paw contact effectors generically (humanoid + quadruped)
    foot_keys = (
        "left_foot", "right_foot", "left_toes", "right_toes",
        "left_front_paw", "right_front_paw", "left_hind_paw", "right_hind_paw",
    )
    rest_ys = [float(clip.rest_world[clip.rig[k]][1, 3]) for k in foot_keys if k in clip.rig]
    if floor_y is None:
        eff_floor = min(rest_ys) if rest_ys else 0.0
    else:
        eff_floor = float(floor_y)

    foot_positions: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        if f"{side}_foot" in clip.rig:
            f_pos = world[clip.rig[f"{side}_foot"]][:, :3, 3].copy()
            if f"{side}_toes" in clip.rig:
                t_pos = world[clip.rig[f"{side}_toes"]][:, :3, 3]
                f_pos[:, 1] = np.minimum(f_pos[:, 1], t_pos[:, 1])
            foot_positions[f"{side}_foot"] = f_pos
    for paw in ("left_front_paw", "right_front_paw", "left_hind_paw", "right_hind_paw"):
        if paw in clip.rig:
            foot_positions[paw] = world[clip.rig[paw]][:, :3, 3].copy()

    root_idx = clip.rig.get("hips")
    if root_idx is None and clip.resolved_rig.root_bone:
        nodes = doc.gltf.get("nodes", [])
        for i, n in enumerate(nodes):
            if n.get("name") == clip.resolved_rig.root_bone:
                root_idx = i
                break
    roots = world[root_idx][:, :3, 3] if root_idx is not None and root_idx in world else None

    quats: dict[str, np.ndarray] = {}
    nodes = doc.gltf.get("nodes", [])
    for node_idx, path in clip.channels:
        if path == "rotation":
            name = str(nodes[node_idx].get("name") or f"Node_{node_idx}")
            quats[name] = clip.track(node_idx, "rotation")

    foot_root = _compute_foot_and_root_metrics(
        clip.times,
        roots,
        foot_positions,
        floor_y=eff_floor,
        sole_offset=0.0,
        contact_height_eps=contact_height_eps,
        skating_speed_mps=skating_speed_mps,
    )
    ang = _compute_angular_velocity_stats(clip.times, quats, spike_deg_per_sec)
    return {**foot_root, **ang, "frameCount": int(len(clip.times))}
