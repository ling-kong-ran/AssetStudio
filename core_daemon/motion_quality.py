"""Check measured poses before interpolation, then estimate support in a fixed camera.

Times are seconds. All diagnostics refer to the sampled *input*, even when the
export clips empty leading/trailing samples. No media or local paths go in extras.
"""
from __future__ import annotations

import json
import struct
from collections import Counter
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
           source_fps: float, foot_lock: bool,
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
        "correction": correction, "footLock": foot_lock,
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
    if size > len(blob) - 20:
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


# What the recorded clips that ship with the app stay within, with some room. Metres are those of a person: a body twice as big
# has twice as many of each.
FAST = 3800.0  # degrees per second a joint may turn
SNAP = 3000.0  # degrees per second one frame may turn faster than both of its neighbours: more is a flip, not a swing
NEAR = 0.03  # metres above its rest height at which a joint of the foot still touches the ground
SLIDE = 0.35  # metres per second of a foot that carries the body
SLID_S = 0.2  # seconds a slide lasts before anyone sees it
STAYS = 0.18  # metres the root of a clip that walks on the spot may go
UNDER = 0.005  # metres under the ground that are counted
SUNK = 0.035  # metres under the ground that anyone sees


def _compute_angular_velocity_stats(times: np.ndarray, quats: dict[str, np.ndarray]) -> dict[str, Any]:
    speeds: dict[str, np.ndarray] = {}
    dts = np.maximum(np.diff(times), 1e-4)
    for joint, raw_q in quats.items():
        arr = np.asarray(raw_q, dtype=np.float64)
        if len(times) < 2 or arr.shape != (len(times), 4):
            continue
        q = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
        speeds[joint] = np.degrees(2.0 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0.0, 1.0))) / dts
    spikes: set[int] = set()
    for speed in speeds.values():
        lone = speed - np.maximum(np.r_[speed[1:], 0.0], np.r_[0.0, speed[:-1]])
        spikes.update(int(i + 1) for i in np.flatnonzero((speed > FAST) | (lone > SNAP)))
    worst = max(speeds, key=lambda joint: speeds[joint].max(), default=None)
    return {
        "maxAngularVelocityDegPerSec": round(float(speeds[worst].max()), 2) if worst else 0.0,
        "p95AngularVelocityDegPerSec": round(float(np.quantile(np.concatenate(list(speeds.values())), 0.95)), 2) if worst else 0.0,
        "worstJoint": worst,
        "angularSpikeFrames": sorted(spikes)[:32],
        "angularSpikeCount": len(spikes),
    }


def _belt(roots: np.ndarray, steps: list[np.ndarray], low: list[np.ndarray], size: float) -> np.ndarray:
    """(x, z) speed of the ground under a clip that walks on the spot: that of its planted feet."""
    if float(np.ptp(roots[:, 0]) + np.ptp(roots[:, 2])) >= STAYS * size or not any(on.any() for on in low):
        return np.zeros(2)
    return np.median(np.concatenate([step[on] for step, on in zip(steps, low)]), axis=0)


def _compute_foot_and_root_metrics(
    times: np.ndarray,
    roots: np.ndarray | None,
    feet: dict[str, list[tuple[np.ndarray, float]]],
    *,
    standing: float,
    size: float,
    ground: np.ndarray | None = None,
) -> dict[str, Any]:
    """`feet`: the joints of every foot, each with its places and its height when the foot is flat on the ground.
    `standing`: the height of the root at rest. `size`: how big the body is, 1 for a person."""
    n = len(times)
    dts = np.maximum(np.diff(times), 1e-4)
    # A foot goes under the ground with its lowest joint.
    under = np.zeros(n)
    heights = np.full(n, np.inf)
    for joints in feet.values():
        above = np.min([pos[:, 1] for pos, _ in joints], axis=0) - min(rest for _, rest in joints)
        under, heights = np.maximum(under, -above), np.minimum(heights, above)

    # Of all joints on the ground one stands still, or the body slides. Someone who lies down is carried by more than feet.
    joints = [joint for rows in feet.values() for joint in rows]
    slide = np.zeros(max(n - 1, 0))
    on_ground = np.zeros(max(n - 1, 0), bool)
    if n >= 2 and joints:
        low = [(pos[1:, 1] < rest + NEAR * size) & (pos[:-1, 1] < rest + NEAR * size) for pos, rest in joints]
        steps = [np.diff(pos[:, [0, 2]], axis=0) / dts[:, None] for pos, _ in joints]
        belt = _belt(roots, steps, low, size) if roots is not None else np.zeros(2)
        stillest = np.min([np.where(on, np.linalg.norm(step - belt, axis=1), np.inf) for step, on in zip(steps, low)], axis=0)
        on_ground = np.isfinite(stillest)
        if roots is not None:
            on_ground &= roots[1:, 1] > 0.5 * standing + (ground[1:] if ground is not None else 0.)
        slide = np.where(on_ground, stillest, 0.0)
    bad = np.zeros(len(slide), bool)
    edges = np.flatnonzero(np.diff(np.r_[0, (slide > SLIDE * size).astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        bad[a:b] = times[b] - times[a] >= SLID_S - 1e-6

    skating = [int(i + 1) for i in np.flatnonzero(bad)]
    sunk = [int(i) for i in np.flatnonzero(under > UNDER * size)]
    deep = float(under.max()) if n else 0.0
    moved = np.linalg.norm(np.diff(roots, axis=0), axis=1) if roots is not None and n >= 2 else np.zeros(0)
    return {
        "maxFootSkatingMps": round(float(slide[bad].max()) if bad.any() else 0.0, 4),
        "meanFootSkatingMps": round(float(slide[on_ground].mean()) if on_ground.any() else 0.0, 4),
        "totalFootSlipMeters": round(float((slide * dts)[bad].sum()) if bad.any() else 0.0, 4),
        "skatingFrames": skating[:32],
        "skatingFrameCount": len(skating),
        "maxGroundPenetrationMeters": round(deep, 4),
        "sinksIntoGround": deep > SUNK * size,
        "meanGroundPenetrationMeters": round(float(under[sunk].mean()) if sunk else 0.0, 4),
        "penetrationFrames": sunk[:32],
        "penetrationFrameCount": len(sunk),
        "lowestFootHeightMeters": round(float(heights.min()), 4) if feet and n else 0.0,
        "rootHorizontalDisplacementMeters": round(float(np.linalg.norm(roots[-1, [0, 2]] - roots[0, [0, 2]])), 4) if len(moved) else 0.0,
        "maxRootStepMeters": round(float(moved.max()), 4) if len(moved) else 0.0,
    }


def evaluate_kinematics(
    times: np.ndarray | list[float],
    roots: np.ndarray,
    quats: dict[str, np.ndarray],
    *,
    joints: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute physical kinematics metrics on canonical skeleton trajectories."""
    from . import motion_engine

    t_arr = np.asarray(times, dtype=np.float64).reshape(-1)
    r_arr = np.asarray(roots, dtype=np.float64).reshape(-1, 3)
    n = len(t_arr)
    joint_spec = joints or motion_engine.JOINTS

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

    feet = {fk: [(world_pos[fk], motion_engine._FOOT_SOLE_H)] for fk in ("LeftFoot", "RightFoot") if fk in world_pos}
    return {**_compute_foot_and_root_metrics(t_arr, r_arr, feet, standing=float(motion_engine._HIPS_REST[1]), size=1.0),
            **_compute_angular_velocity_stats(t_arr, quats), "frameCount": int(n)}


def evaluate_glb_kinematics(
    glb_or_path: Any,
    *,
    clip_index: int = 0,
    fps: float = 30.0,
    store: Any | None = None,
    asset_id: str | None = None,
    rig_profile: dict[str, Any] | None = None,
    bone_map: dict[str, Any] | None = None,
    skeleton_standard: str | None = None,
) -> dict[str, Any]:
    """Compute physical kinematics metrics directly on any rigged or skeleton GLB."""
    from . import glb_file, motion_edit

    doc = glb_or_path if isinstance(glb_or_path, glb_file.Document) else motion_edit._load_glb(glb_or_path)
    anims = doc.gltf.get("animations") or []
    if not anims:
        none = np.zeros(0)
        return {**_compute_foot_and_root_metrics(none, None, {}, standing=0.0, size=1.0), **_compute_angular_velocity_stats(none, {}),
                "frameCount": 0}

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

    levels = clip.floor_offsets()
    feet: dict[str, list[tuple[np.ndarray, float]]] = {}
    for foot, parts in (("left_foot", ("left_foot", "left_toes")), ("right_foot", ("right_foot", "right_toes")),
                        *((paw, (paw,)) for paw in ("left_front_paw", "right_front_paw", "left_hind_paw", "right_hind_paw"))):
        joints = [(world[clip.rig[part]][:, :3, 3], float(clip.rest_world[clip.rig[part]][1, 3])) for part in parts if part in clip.rig]
        if joints:
            if foot in levels:
                offset = levels[foot][:, None] * np.array([0., 1., 0.])
                joints = [(place - offset, rest) for place, rest in joints]
            feet[foot] = joints

    root_idx = clip.rig.get("hips")
    if root_idx is None and clip.resolved_rig.root_bone:
        root_idx = motion_edit._find_joint_node(doc.gltf, clip.resolved_rig.root_bone, rig_map=clip.rig, asset_id=asset_id)
    roots = world[root_idx][:, :3, 3] if root_idx is not None and root_idx in world else None

    quats: dict[str, np.ndarray] = {}
    nodes = doc.gltf.get("nodes", [])
    names = Counter(node.get("name") for node in nodes)
    for node_idx, path in clip.channels:
        if path == "rotation":
            name = str(nodes[node_idx].get("name") or f"Node_{node_idx}")
            if names[name] > 1:
                name = f"{name} (#{node_idx})"
            quats[name] = clip.track(node_idx, "rotation")

    # The ground lies where the lowest joint of the feet is at rest.
    ground = min((rest for joints in feet.values() for _, rest in joints), default=0.0)
    standing = float(clip.rest_world[root_idx][1, 3]) - ground if roots is not None else 0.0
    floor = ground + np.minimum(levels["left_foot"], levels["right_foot"])
    return {**_compute_foot_and_root_metrics(clip.times, roots, feet, standing=standing, size=clip.size, ground=floor),
            **_compute_angular_velocity_stats(clip.times, quats), "frameCount": int(len(clip.times))}
