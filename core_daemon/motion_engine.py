"""Skeletal motion core for text-plan and monocular video to GLB 2.0.

Monocular video limitations: MediaPipe Pose world landmarks are hip-centered
and cannot recover absolute metric camera-space root translation without depth
or calibration. Root motion is therefore kept relative to the character's rest
hip height with optional foot-contact grounding and bounded anti-drift locking.
"""
from __future__ import annotations

import json
import math
import os
import struct
from typing import Any

import numpy as np
from .i18n import tr
from . import motion_quality
from .motion_quality import InsufficientPoseError as InsufficientPoseError

JOINT_ORDER: tuple[str, ...] = (
    "Hips", "Spine", "Chest", "Neck", "Head",
    "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightUpperArm", "RightLowerArm", "RightHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
    "RightUpperLeg", "RightLowerLeg", "RightFoot",
)

# Right-handed glTF Y-up rest pose (character faces +Z, +X is character's left).
JOINTS: dict[str, dict[str, Any]] = {
    "Hips": {"parent": None, "offset": (0.0, 0.94, 0.0)},
    "Spine": {"parent": "Hips", "offset": (0.0, 0.14, 0.0)},
    "Chest": {"parent": "Spine", "offset": (0.0, 0.20, 0.0)},
    "Neck": {"parent": "Chest", "offset": (0.0, 0.16, 0.0)},
    "Head": {"parent": "Neck", "offset": (0.0, 0.12, 0.0)},
    "LeftUpperArm": {"parent": "Chest", "offset": (0.18, 0.11, 0.0)},
    "LeftLowerArm": {"parent": "LeftUpperArm", "offset": (0.27, 0.0, 0.0)},
    "LeftHand": {"parent": "LeftLowerArm", "offset": (0.25, 0.0, 0.0)},
    "RightUpperArm": {"parent": "Chest", "offset": (-0.18, 0.11, 0.0)},
    "RightLowerArm": {"parent": "RightUpperArm", "offset": (-0.27, 0.0, 0.0)},
    "RightHand": {"parent": "RightLowerArm", "offset": (-0.25, 0.0, 0.0)},
    "LeftUpperLeg": {"parent": "Hips", "offset": (0.10, -0.04, 0.0)},
    "LeftLowerLeg": {"parent": "LeftUpperLeg", "offset": (0.0, -0.43, 0.0)},
    "LeftFoot": {"parent": "LeftLowerLeg", "offset": (0.0, -0.42, 0.0)},
    "RightUpperLeg": {"parent": "Hips", "offset": (-0.10, -0.04, 0.0)},
    "RightLowerLeg": {"parent": "RightUpperLeg", "offset": (0.0, -0.43, 0.0)},
    "RightFoot": {"parent": "RightLowerLeg", "offset": (0.0, -0.42, 0.0)},
}

_Q_ID = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
_HIPS_REST = np.asarray(JOINTS["Hips"]["offset"], dtype=np.float64)
_FOOT_SOLE_H = 0.05
_MAX_TEXT_DURATION = 120.0
_MAX_TEXT_FRAMES = 1800
_MAX_VIDEO_SECONDS = 30.0
_MAX_VIDEO_FPS = 30.0
_MAX_VIDEO_FRAMES = 900
_MAX_VIDEO_DIM = 640


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64) if fallback is None else fallback.copy()
    return v / n


def _q_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-8:
        return _Q_ID.copy()
    return q / n


def _q_inv(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def _q_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[:3]
    t = 2.0 * np.cross(qv, v)
    return v + q[3] * t + np.cross(qv, t)


def _q_from_to(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u, v = _unit(u), _unit(v)
    d = float(np.dot(u, v))
    if d > 0.999999:
        return _Q_ID.copy()
    if d < -0.999999:
        ax = np.cross(u, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(ax) < 1e-4:
            ax = np.cross(u, np.array([0.0, 0.0, 1.0]))
        ax = _unit(ax)
        return np.array([ax[0], ax[1], ax[2], 0.0], dtype=np.float64)
    c = np.cross(u, v)
    return _q_norm(np.array([c[0], c[1], c[2], 1.0 + d], dtype=np.float64))


def _q_from_mat(r: np.ndarray) -> np.ndarray:
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = math.sqrt(max(1e-12, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    return _q_norm(np.array(q, dtype=np.float64))


def _q_from_euler_deg(rx: float, ry: float, rz: float) -> np.ndarray:
    hx, hy, hz = math.radians(rx) * 0.5, math.radians(ry) * 0.5, math.radians(rz) * 0.5
    qx = np.array([math.sin(hx), 0.0, 0.0, math.cos(hx)], dtype=np.float64)
    qy = np.array([0.0, math.sin(hy), 0.0, math.cos(hy)], dtype=np.float64)
    qz = np.array([0.0, 0.0, math.sin(hz), math.cos(hz)], dtype=np.float64)
    return _q_norm(_q_mul(_q_mul(qz, qy), qx))


def _q_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    t = max(0.0, min(1.0, float(t)))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return _q_norm(q0 + t * (q1 - q0))
    th = math.acos(min(1.0, dot))
    s = math.sin(th)
    return _q_norm((math.sin((1.0 - t) * th) / s) * q0 + (math.sin(t * th) / s) * q1)


def _frame_quat(left_hint: np.ndarray, up_axis: np.ndarray) -> np.ndarray:
    y = _unit(up_axis, np.array([0.0, 1.0, 0.0]))
    z = _unit(np.cross(left_hint, y), np.array([0.0, 0.0, 1.0]))
    x = _unit(np.cross(y, z), np.array([1.0, 0.0, 0.0]))
    return _q_from_mat(np.column_stack((x, y, z)))


def _align_track(qs: list[np.ndarray]) -> np.ndarray:
    arr = np.empty((len(qs), 4), dtype=np.float64)
    for i, q in enumerate(qs):
        qn = _q_norm(q)
        if i > 0 and float(np.dot(arr[i - 1], qn)) < 0.0:
            qn = -qn
        arr[i] = qn
    return arr


def _smooth_quats(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    n = len(arr)
    if n < 3:
        return arr
    w = (0.1, 0.2, 0.4, 0.2, 0.1)
    cur = arr.copy()
    for _ in range(passes):
        nxt = np.empty_like(cur)
        for i in range(n):
            acc = np.zeros(4, dtype=np.float64)
            ref = cur[i]
            for k, wk in enumerate(w, start=-2):
                q = cur[max(0, min(n - 1, i + k))]
                acc += wk * (-q if float(np.dot(ref, q)) < 0.0 else q)
            nxt[i] = _q_norm(acc)
        cur = _align_track([nxt[i] for i in range(n)])
    return cur


def _smooth_vec3(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    n = len(arr)
    if n < 3:
        return arr
    w = (0.1, 0.2, 0.4, 0.2, 0.1)
    cur = arr.copy()
    for _ in range(passes):
        nxt = np.empty_like(cur)
        for i in range(n):
            nxt[i] = sum(wk * cur[max(0, min(n - 1, i + k))] for k, wk in enumerate(w, start=-2))
        cur = nxt
    return cur


def _savgol_smooth_quats(arr: np.ndarray, window: int = 11, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay temporal smoothing for hemisphere-aligned quaternions with graceful fallback."""
    n = len(arr)
    aligned = _align_track([arr[i] for i in range(n)])
    if n < 7:
        return _smooth_quats(aligned, passes=2)
    try:
        from scipy.signal import savgol_filter
    except ImportError:
        return _smooth_quats(aligned, passes=2)
    win = min(window, n if n % 2 == 1 else n - 1)
    if win < 5:
        return _smooth_quats(aligned, passes=2)
    poly = min(polyorder, win - 2)
    filtered = savgol_filter(aligned, window_length=win, polyorder=poly, axis=0)
    return _align_track([_q_norm(filtered[i]) for i in range(n)])


def _savgol_smooth_vec3(arr: np.ndarray, window: int = 11, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay temporal smoothing for 3D root trajectories with graceful fallback."""
    n = len(arr)
    if n < 7:
        return _smooth_vec3(arr, passes=2)
    try:
        from scipy.signal import savgol_filter
    except ImportError:
        return _smooth_vec3(arr, passes=2)
    win = min(window, n if n % 2 == 1 else n - 1)
    if win < 5:
        return _smooth_vec3(arr, passes=2)
    poly = min(polyorder, win - 2)
    return np.asarray(savgol_filter(arr, window_length=win, polyorder=poly, axis=0), dtype=np.float64)


def _interp_quats(times: np.ndarray, raw: list[np.ndarray | None]) -> list[np.ndarray]:
    valid = [i for i, q in enumerate(raw) if q is not None]
    if not valid:
        return [_Q_ID.copy() for _ in raw]
    out = [_Q_ID.copy() for _ in raw]
    for i in range(valid[0] + 1):
        out[i] = raw[valid[0]].copy()  # type: ignore[union-attr]
    for i in range(valid[-1], len(raw)):
        out[i] = raw[valid[-1]].copy()  # type: ignore[union-attr]
    for idx in range(len(valid) - 1):
        a, b = valid[idx], valid[idx + 1]
        qa, qb = raw[a], raw[b]
        out[a] = qa.copy()  # type: ignore[union-attr]
        dt = max(float(times[b] - times[a]), 1e-9)
        for i in range(a + 1, b):
            out[i] = _q_slerp(qa, qb, float(times[i] - times[a]) / dt)  # type: ignore[arg-type]
    return out


def _interp_vec3(times: np.ndarray, raw: list[np.ndarray | None], default: np.ndarray) -> np.ndarray:
    valid = [i for i, v in enumerate(raw) if v is not None]
    if not valid:
        return np.tile(default, (len(raw), 1))
    out = np.empty((len(raw), 3), dtype=np.float64)
    out[: valid[0] + 1] = raw[valid[0]]
    out[valid[-1] :] = raw[valid[-1]]
    for idx in range(len(valid) - 1):
        a, b = valid[idx], valid[idx + 1]
        va, vb = raw[a], raw[b]
        out[a] = va
        dt = max(float(times[b] - times[a]), 1e-9)
        for i in range(a + 1, b):
            al = float(times[i] - times[a]) / dt
            out[i] = (1.0 - al) * va + al * vb  # type: ignore[operator]
    return out


def _parse_vec3(val: Any, *, field_name: str) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(tr("{field} 必须包含 3 个数值", field=field_name))
    try:
        nums = [float(x) for x in val]
    except (TypeError, ValueError) as exc:
        raise ValueError(tr("{field} 包含无效数值", field=field_name)) from exc
    if not all(math.isfinite(x) for x in nums):
        raise ValueError(tr("{field} 必须为有限数值", field=field_name))
    return np.array(nums, dtype=np.float64)


def _build_glb(name: str, times: np.ndarray, roots: np.ndarray, quats: dict[str, np.ndarray],
               *, quality: dict | None = None) -> bytes:
    """Build a pure-skeleton GLB 2.0 motion clip (no placeholder geometry; previews retarget onto mannequin/characters)."""
    buf = bytearray()
    views: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []

    def add_acc(arr: np.ndarray, ctype: int, atype: str, target: int | None = None, mm: bool = False) -> int:
        data = np.ascontiguousarray(arr)
        if not np.all(np.isfinite(data)):
            raise ValueError(tr("生成 GLB 时检测到非法非有限数值"))
        pad = (-len(buf)) & 3
        if pad:
            buf.extend(b"\x00" * pad)
        off = len(buf)
        raw = data.tobytes()
        buf.extend(raw)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        views.append(bv)
        acc: dict[str, Any] = {"bufferView": len(views) - 1, "componentType": ctype, "count": int(data.shape[0]), "type": atype}
        if mm:
            acc["min"] = [float(data.min())] if data.ndim == 1 else [float(x) for x in data.min(axis=0)]
            acc["max"] = [float(data.max())] if data.ndim == 1 else [float(x) for x in data.max(axis=0)]
        accs.append(acc)
        return len(accs) - 1

    # Pure-skeleton inverse bind matrices (column-major 4x4 for T-pose rest hierarchy)
    world_pos: dict[str, np.ndarray] = {}
    ibms = np.zeros((len(JOINT_ORDER), 16), dtype="<f4")
    for i, j in enumerate(JOINT_ORDER):
        off_v = np.asarray(JOINTS[j]["offset"], dtype=np.float64)
        p_name = JOINTS[j]["parent"]
        wp = off_v if p_name is None else world_pos[p_name] + off_v
        world_pos[j] = wp
        ibms[i, 0] = 1.0
        ibms[i, 5] = 1.0
        ibms[i, 10] = 1.0
        ibms[i, 15] = 1.0
        ibms[i, 12] = float(-wp[0])
        ibms[i, 13] = float(-wp[1])
        ibms[i, 14] = float(-wp[2])
    ibm_acc = add_acc(ibms, 5126, "MAT4")

    t32 = np.asarray(times, dtype="<f4").copy()
    for i in range(1, len(t32)):
        if t32[i] <= t32[i - 1]:
            t32[i] = np.nextafter(t32[i - 1], np.float32(np.inf))
    t_acc = add_acc(t32, 5126, "SCALAR", None, True)
    r_acc = add_acc(np.asarray(roots, dtype="<f4"), 5126, "VEC3")
    samplers = [{"input": t_acc, "interpolation": "LINEAR", "output": r_acc}]
    channels = [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]

    idx_map = {j: i for i, j in enumerate(JOINT_ORDER)}
    children: dict[int, list[int]] = {i: [] for i in range(len(JOINT_ORDER))}
    for i, j in enumerate(JOINT_ORDER):
        p = JOINTS[j]["parent"]
        if p is not None:
            children[idx_map[p]].append(i)

    nodes: list[dict[str, Any]] = []
    for i, j in enumerate(JOINT_ORDER):
        q32 = np.asarray(quats[j], dtype="<f4")
        q32 = q32 / np.maximum(np.linalg.norm(q32, axis=1, keepdims=True), 1e-8)
        q_acc = add_acc(q32, 5126, "VEC4")
        samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": q_acc})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": i, "path": "rotation"}})
        # Always store neutral T-pose bind TRS on nodes so retargeting uses true bind pose (never cancels frame 0!)
        tr_off = [float(x) for x in JOINTS[j]["offset"]]
        nd: dict[str, Any] = {"name": j, "translation": tr_off, "rotation": [0.0, 0.0, 0.0, 1.0]}
        if children[i]:
            nd["children"] = children[i]
        nodes.append(nd)

    pad = (-len(buf)) & 3
    if pad:
        buf.extend(b"\x00" * pad)
    gltf = {
        "asset": {"version": "2.0", "generator": "assest_studio.motion_engine"},
        "scene": 0, "scenes": [{"name": name, "nodes": [0]}],
        "nodes": nodes,
        "skins": [{"name": "Humanoid_17Bone", "skeleton": 0, "joints": list(range(len(JOINT_ORDER))), "inverseBindMatrices": ibm_acc}],
        "animations": [{"name": name, "channels": channels, "samplers": samplers}],
        "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": len(buf)}],
    }
    if quality is not None:
        gltf["asset"]["extras"] = {"sourceQuality": quality}
    jbytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    jpad = (-len(jbytes)) & 3
    if jpad:
        jbytes += b" " * jpad
    total = 12 + 8 + len(jbytes) + 8 + len(buf)
    return struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(jbytes), 0x4E4F534A) + jbytes + struct.pack("<II", len(buf), 0x004E4942) + bytes(buf)


def text_motion_glb(plan: dict) -> bytes:
    """Compile a normalized text-driven keyframe plan into a self-contained GLB 2.0."""
    if not isinstance(plan, dict):
        raise ValueError(tr("动作方案必须为字典对象（dict）"))
    name = str(plan.get("name") or "text_motion").strip() or "text_motion"
    try:
        fps = float(plan.get("fps", 30.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(tr("动作方案的 fps 必须为有效数值")) from exc
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(tr("动作方案的 fps 必须为正的有限数值"))
    fps = max(1.0, min(120.0, fps))
    dur_raw = plan.get("duration")
    dur_opt: float | None = None
    if dur_raw is not None:
        try:
            dur_opt = float(dur_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(tr("动作方案的 duration 必须为有效数值")) from exc
        if not math.isfinite(dur_opt) or dur_opt <= 0.0:
            raise ValueError(tr("动作方案的 duration 必须为正的有限数值"))

    poses = plan.get("poses")
    if not isinstance(poses, list) or not poses:
        raise ValueError(tr("动作方案缺少非空的 poses 关键帧列表"))

    parsed: list[tuple[float, int, np.ndarray | None, dict[str, np.ndarray], str]] = []
    for idx, p in enumerate(poses):
        if not isinstance(p, dict):
            raise ValueError(tr("第 {idx} 个关键帧必须为字典对象", idx=idx))
        try:
            t = float(p["time"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(tr("第 {idx} 个关键帧缺少有效的 time 数值", idx=idx)) from exc
        if not math.isfinite(t) or t < -1e-6:
            raise ValueError(tr("第 {idx} 个关键帧的 time 必须为非负有限数值", idx=idx))
        raw_rots = p.get("rotations")
        if raw_rots is None:
            rots_in: dict[str, Any] = {}
        elif isinstance(raw_rots, dict):
            rots_in = raw_rots
        else:
            raise ValueError(tr("第 {idx} 个关键帧的 rotations 必须为字典对象", idx=idx))
        rots: dict[str, np.ndarray] = {}
        for j, raw_v in rots_in.items():
            if j not in JOINTS:
                raise ValueError(
                    tr("第 {idx} 个关键帧包含未知骨骼 {joint}", idx=idx, joint=str(j))
                )
            if raw_v is None:
                continue
            v = _parse_vec3(raw_v, field_name=f"poses[{idx}].rotations.{j}")
            rots[j] = _q_from_euler_deg(float(v[0]), float(v[1]), float(v[2]))
        raw_ease = p.get("ease")
        ease_mode = "smooth" if raw_ease is None or str(raw_ease).strip() == "" else str(raw_ease).strip().lower()
        if ease_mode not in ("smooth", "snap_in", "snap_out", "linear"):
            raise ValueError(
                tr(
                    "第 {idx} 个关键帧的 ease 值无效：{ease}，可选值：smooth, snap_in, snap_out, linear",
                    idx=idx,
                    ease=ease_mode,
                )
            )
        raw_root = p.get("root")
        root_vec = _parse_vec3(raw_root, field_name=f"poses[{idx}].root") if raw_root is not None else None
        parsed.append((max(0.0, t), idx, root_vec, rots, ease_mode))

    parsed.sort(key=lambda item: (item[0], item[1]))
    k_times: list[float] = []
    k_roots: list[np.ndarray | None] = []
    k_eases: list[str] = []
    k_rots: dict[str, list[np.ndarray | None]] = {j: [] for j in JOINT_ORDER}
    for t, _, root, rots, ease_mode in parsed:
        if k_times and abs(t - k_times[-1]) < 1e-6:
            if root is not None:
                k_roots[-1] = root
            k_eases[-1] = ease_mode
            for j, q in rots.items():
                k_rots[j][-1] = q
        else:
            k_times.append(t)
            k_roots.append(root)
            k_eases.append(ease_mode)
            for j in JOINT_ORDER:
                k_rots[j].append(rots.get(j))

    kt = np.asarray(k_times, dtype=np.float64)
    kr = _interp_vec3(kt, k_roots, np.zeros(3, dtype=np.float64)) + _HIPS_REST
    kq = {j: _interp_quats(kt, k_rots[j]) for j in JOINT_ORDER}

    duration = min(_MAX_TEXT_DURATION, max(float(kt[-1]), dur_opt or 0.0, 1.0 / fps))
    n_frames = max(2, min(_MAX_TEXT_FRAMES, int(round(duration * fps)) + 1))
    times = np.linspace(0.0, duration, n_frames, dtype=np.float64)
    roots = np.empty((n_frames, 3), dtype=np.float64)
    quats: dict[str, np.ndarray] = {j: np.empty((n_frames, 4), dtype=np.float64) for j in JOINT_ORDER}
    for fi, t in enumerate(times):
        pos = int(np.searchsorted(kt, t, side="right")) - 1
        if pos < 0:
            roots[fi] = kr[0]
            for j in JOINT_ORDER:
                quats[j][fi] = kq[j][0]
        elif pos >= len(kt) - 1:
            roots[fi] = kr[-1]
            for j in JOINT_ORDER:
                quats[j][fi] = kq[j][-1]
        else:
            al = float(t - kt[pos]) / max(float(kt[pos + 1] - kt[pos]), 1e-9)
            ease = k_eases[pos + 1]
            if ease == "linear":
                al_s = al
            elif ease == "snap_in":
                al_s = al * al * al
            elif ease == "snap_out":
                inv = 1.0 - al
                al_s = 1.0 - inv * inv * inv
            else:
                al_s = al * al * (3.0 - 2.0 * al)
            roots[fi] = (1.0 - al_s) * kr[pos] + al_s * kr[pos + 1]
            for j in JOINT_ORDER:
                quats[j][fi] = _q_slerp(kq[j][pos], kq[j][pos + 1], al_s)
    for j in JOINT_ORDER:
        quats[j] = _align_track([quats[j][i] for i in range(n_frames)])

    # Ground feet cleanly so rotating Hips/legs never sinks boots into the floor
    if plan.get("ground_feet", True):
        for fi in range(n_frames):
            lf, rf = _fk_feet(quats, fi)
            min_y = min(float(lf[1]), float(rf[1]))
            floor_y = _FOOT_SOLE_H - min_y
            if roots[fi, 1] < floor_y:
                roots[fi, 1] = floor_y
    return _build_glb(name, times, roots, quats)


def _solve_frame(pts: np.ndarray, vis: np.ndarray) -> dict[str, np.ndarray | None]:
    hip_c = 0.5 * (pts[23] + pts[24])
    sho_c = 0.5 * (pts[11] + pts[12])
    trunk_up = _unit(sho_c - hip_c)
    q_hips = _frame_quat(_unit(pts[23] - pts[24]), trunk_up)
    q_chest_w = _frame_quat(_unit(pts[11] - pts[12]), trunk_up)
    q_half = _q_slerp(_Q_ID, _q_mul(_q_inv(q_hips), q_chest_w), 0.5)
    ql: dict[str, np.ndarray | None] = {j: None for j in JOINT_ORDER}
    qw: dict[str, np.ndarray] = {"Hips": q_hips}
    ql["Hips"] = q_hips
    ql["Spine"] = q_half
    qw["Spine"] = _q_mul(q_hips, q_half)
    ql["Chest"] = q_half
    qw["Chest"] = _q_mul(qw["Spine"], q_half)

    if vis[0] >= 0.4 and (vis[7] >= 0.35 or vis[8] >= 0.35):
        ear_c = 0.5 * (pts[7] + pts[8])
        fwd = _unit(pts[0] - ear_c, np.array([0.0, 0.0, 1.0]))
        left_h = _unit(pts[7] - pts[8], _unit(pts[11] - pts[12]))
        up_h = _unit(np.cross(fwd, left_h), trunk_up)
        q_head_w = _frame_quat(left_h, up_h)
        q_rel = _q_mul(_q_inv(qw["Chest"]), q_head_w)
        ql["Neck"] = _q_slerp(_Q_ID, q_rel, 0.35)
        qw["Neck"] = _q_mul(qw["Chest"], ql["Neck"])  # type: ignore[arg-type]
        ql["Head"] = _q_mul(_q_inv(qw["Neck"]), q_head_w)
        qw["Head"] = q_head_w
    else:
        qw["Neck"] = qw["Head"] = qw["Chest"]

    def _solve_chain_with_pole(
        upper_j: str,
        lower_j: str,
        parent_j: str,
        i_root: int,
        i_mid: int,
        i_end: int,
        rest_axis: tuple[float, float, float],
        rest_pole: tuple[float, float, float],
    ) -> None:
        seg1 = pts[i_mid] - pts[i_root]
        seg2 = pts[i_end] - pts[i_mid]
        if vis[i_root] >= 0.4 and vis[i_mid] >= 0.4 and float(np.linalg.norm(seg1)) > 0.03:
            d1_w = _unit(seg1)
            q_parent = qw[parent_j]
            local_d1 = _q_rot(_q_inv(q_parent), d1_w)
            rest_a = _unit(np.asarray(rest_axis, dtype=np.float64))
            q_swing = _q_from_to(rest_a, local_d1)
            # Recover limb twist/roll from the 3-point bend plane when elbow/knee is bent (> 10 deg)
            if vis[i_end] >= 0.4 and float(np.linalg.norm(seg2)) > 0.03:
                d2_w = _unit(seg2)
                bend_cross = np.cross(d1_w, d2_w)
                bend_sin = float(np.linalg.norm(bend_cross))
                if bend_sin > 0.18:
                    pole_w = bend_cross / bend_sin
                    local_pole = _q_rot(_q_inv(q_parent), pole_w)
                    rest_p = _unit(np.asarray(rest_pole, dtype=np.float64))
                    swung_p = _q_rot(q_swing, rest_p)
                    # Project both onto plane orthogonal to local_d1
                    p_cur = swung_p - float(np.dot(swung_p, local_d1)) * local_d1
                    p_tgt = local_pole - float(np.dot(local_pole, local_d1)) * local_d1
                    if float(np.linalg.norm(p_cur)) > 1e-4 and float(np.linalg.norm(p_tgt)) > 1e-4:
                        q_twist = _q_from_to(_unit(p_cur), _unit(p_tgt))
                        blend = min(1.0, (bend_sin - 0.18) / 0.25)
                        q_swing = _q_mul(_q_slerp(_Q_ID, q_twist, blend), q_swing)
            ql[upper_j] = _q_norm(q_swing)
            qw[upper_j] = _q_mul(q_parent, ql[upper_j])  # type: ignore[arg-type]
        else:
            qw[upper_j] = qw[parent_j]

        if vis[i_mid] >= 0.4 and vis[i_end] >= 0.4 and float(np.linalg.norm(seg2)) > 0.03:
            local_d2 = _q_rot(_q_inv(qw[upper_j]), _unit(seg2))
            q_loc2 = _q_from_to(np.asarray(rest_axis, dtype=np.float64), local_d2)
            ql[lower_j] = q_loc2
            qw[lower_j] = _q_mul(qw[upper_j], q_loc2)
        else:
            qw[lower_j] = qw[upper_j]

    # Pole-vector 2-bone chains recover natural arm & leg twist instead of twist-free swing only
    _solve_chain_with_pole("LeftUpperArm", "LeftLowerArm", "Chest", 11, 13, 15, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    _solve_chain_with_pole("RightUpperArm", "RightLowerArm", "Chest", 12, 14, 16, (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0))
    _solve_chain_with_pole("LeftUpperLeg", "LeftLowerLeg", "Hips", 23, 25, 27, (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
    _solve_chain_with_pole("RightUpperLeg", "RightLowerLeg", "Hips", 24, 26, 28, (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))

    end_specs = (
        ("LeftHand", "LeftLowerArm", 15, 19, (1.0, 0.0, 0.0)),
        ("RightHand", "RightLowerArm", 16, 20, (-1.0, 0.0, 0.0)),
        ("LeftFoot", "LeftLowerLeg", 29, 31, (0.0, 0.0, 1.0)),
        ("RightFoot", "RightLowerLeg", 30, 32, (0.0, 0.0, 1.0)),
    )
    for j, parent, ia, ib, rest in end_specs:
        seg = pts[ib] - pts[ia]
        if vis[ia] >= 0.4 and vis[ib] >= 0.4 and float(np.linalg.norm(seg)) > 0.03:
            local_dir = _q_rot(_q_inv(qw[parent]), _unit(seg))
            q_loc = _q_from_to(np.asarray(rest, dtype=np.float64), local_dir)
            ql[j] = q_loc
            qw[j] = _q_mul(qw[parent], q_loc)
        else:
            qw[j] = qw[parent]
    return ql


def _fk_feet(quats: dict[str, np.ndarray], idx: int) -> tuple[np.ndarray, np.ndarray]:
    pos: dict[str, np.ndarray] = {}
    wrot: dict[str, np.ndarray] = {}
    for j in ("Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot"):
        p = JOINTS[j]["parent"]
        if p is None:
            pos[j], wrot[j] = np.zeros(3, dtype=np.float64), quats[j][idx]
        else:
            pos[j] = pos[p] + _q_rot(wrot[p], np.asarray(JOINTS[j]["offset"], dtype=np.float64))
            wrot[j] = _q_mul(wrot[p], quats[j][idx])
    return pos["LeftFoot"], pos["RightFoot"]


def video_motion_glb(
    video_path: str | os.PathLike[str],
    foot_lock: bool = True,
    *,
    backend: str = "auto",
    root_motion_mode: str = "auto",
    smooth_window: int = 11,
) -> bytes:
    """Extract 3D skeletal motion from monocular video via pluggable mocap backend and export GLB 2.0.

    - ``backend``: ``"auto"`` | ``"mediapipe_3d_savgol"`` | ``"gvhmr"`` (or any registered backend).
    - ``root_motion_mode``: ``"auto"`` | ``"world"`` | ``"in_place"`` | ``"relative_hips"``.
      World-space backends (such as GVHMR) preserve true metric XZ+Y root traversal when
      ``root_motion_mode`` is ``"auto"`` or ``"world"``, and can losslessly switch to
      ``"in_place"`` without discarding vertical motion.
    """
    from . import motion_mocap

    if isinstance(video_path, os.PathLike):
        video_path = os.fspath(video_path)
    if not isinstance(video_path, str) or not video_path.strip() or not os.path.isfile(video_path):
        raise FileNotFoundError(tr("视频文件不存在或路径无效：{video_path}", video_path=video_path))

    mode_norm = (root_motion_mode or "auto").strip().lower()
    if mode_norm not in ("auto", "world", "in_place", "relative_hips"):
        raise ValueError(f"Unsupported root_motion_mode {root_motion_mode!r}")

    mocap_backend = motion_mocap.resolve_backend(backend, mode_norm)
    mocap_res = mocap_backend.extract(
        os.path.abspath(video_path) if isinstance(video_path, str) else video_path,
        max_seconds=_MAX_VIDEO_SECONDS,
        max_fps=_MAX_VIDEO_FPS,
        max_frames=_MAX_VIDEO_FRAMES,
        max_dim=_MAX_VIDEO_DIM,
        foot_lock=foot_lock,
    )
    raw_times = mocap_res.times
    raw_frames = mocap_res.frames
    confidence = mocap_res.confidence
    src_fps = mocap_res.source_fps
    limited = mocap_res.limited
    support = mocap_res.screen_support or [None] * len(raw_frames)

    has_world_roots = (
        mocap_res.world_root_positions is not None
        and len(mocap_res.world_root_positions) == len(raw_frames)
    )
    if mode_norm == "world" and not has_world_roots:
        raise motion_mocap.MocapBackendError(
            tr("动捕结果里没有人物走过的路线，无法保留真实位移（world）。请检查 GVHMR 输出的 transl，或者换一种根位移模式（rootMotionMode）重新开始。"),
            backend=mocap_backend.id, status_code=502)
    default_corr = "world-metric" if has_world_roots else "relative-hips"
    lo, hi, report = motion_quality.assess(
        raw_times,
        raw_frames,
        confidence,
        source_fps=src_fps,
        limited=limited,
        foot_lock=foot_lock,
        engine=mocap_res.engine,
        correction=default_corr,
    )
    times = np.asarray(raw_times[lo:hi], dtype=np.float64) - raw_times[lo]
    n = len(times)
    win = max(3, int(smooth_window))
    if win % 2 == 0:
        win += 1
    quats: dict[str, np.ndarray] = {}
    for j in JOINT_ORDER:
        raw_q = [f[j] if f is not None else None for f in raw_frames[lo:hi]]
        quats[j] = _savgol_smooth_quats(_align_track(_interp_quats(times, raw_q)), window=win)

    feet = [_fk_feet(quats, i) for i in range(n)]
    if has_world_roots:
        world_roots = np.asarray(mocap_res.world_root_positions[lo:hi], dtype=np.float64).copy()
        # Shift vertical baseline so lowest foot sole at stance/initial rest touches y=0 cleanly
        sole_offsets = np.array(
            [min(float(lf[1]), float(rf[1])) - _FOOT_SOLE_H for lf, rf in feet],
            dtype=np.float64,
        )
        raw_lowest = world_roots[:, 1] + sole_offsets
        floor_bias = float(np.quantile(raw_lowest, 0.15)) if n >= 4 else float(raw_lowest.min())
        world_roots[:, 1] -= floor_bias
        roots = _savgol_smooth_vec3(world_roots, window=min(win, 7))
        if mode_norm == "in_place":
            roots[:, 0] = roots[0, 0]
            roots[:, 2] = roots[0, 2]
            report["correction"] = "in-place"
            report["rootMotionMode"] = "in_place"
        else:
            report["correction"] = "world-metric"
            report["rootMotionMode"] = "world"
        if foot_lock:
            for i, (lf, rf) in enumerate(feet):
                floor_y = _FOOT_SOLE_H - min(float(lf[1]), float(rf[1]))
                if roots[i, 1] < floor_y:
                    roots[i, 1] = floor_y
    elif foot_lock and mode_norm != "relative_hips":
        lift = motion_quality.flight_height(times, support[lo:hi])
        report["correction"] = "support-aware" if any(support[lo:hi]) else "relative-floor"
        report["rootMotionMode"] = "in_place" if mode_norm == "in_place" else "relative_hips"
        report["airborneFrames"] = int((lift > 0).sum())
        report["maxEstimatedLift"] = round(float(lift.max()), 4)
        roots = np.zeros((n, 3), dtype=np.float64)
        xz = np.zeros(2, dtype=np.float64)
        planting: list[str] = []
        for i, (lf, rf) in enumerate(feet):
            left = lf[1] <= rf[1]
            label = "air" if lift[i] > 0 else "left" if left else "right"
            planting.append(label)
            if i > 0 and label != "air" and mode_norm != "in_place":
                dt = max(float(times[i] - times[i - 1]), 1e-3)
                cur_f, prev_f = (lf, feet[i - 1][0]) if left else (rf, feet[i - 1][1])
                # Never compensate across a support change, missed pose or jump.
                if (
                    planting[-2] == label
                    and raw_frames[lo + i]
                    and raw_frames[lo + i - 1]
                    and float(np.linalg.norm(cur_f - prev_f)) / dt < 0.85
                ):
                    xz -= (cur_f - prev_f)[[0, 2]]
                xz = np.clip(xz * math.exp(-dt * 1.2), -0.55, 0.55)
            roots[i] = [xz[0], _FOOT_SOLE_H - min(float(lf[1]), float(rf[1])), xz[1]]
        report["supportFrames"] = planting
        roots = _savgol_smooth_vec3(roots)
        roots[:, 1] += np.clip(_savgol_smooth_vec3(lift[:, None], window=5, polyorder=2)[:, 0], 0.0, 0.95)
        for i, (lf, rf) in enumerate(feet):
            floor_y = _FOOT_SOLE_H - min(float(lf[1]), float(rf[1]))
            if roots[i, 1] < floor_y:
                roots[i, 1] = floor_y
    else:
        roots = np.tile(_HIPS_REST, (n, 1))
        report["rootMotionMode"] = "in_place" if mode_norm == "in_place" else "relative_hips"
        for i, (lf, rf) in enumerate(feet):
            floor_y = _FOOT_SOLE_H - min(float(lf[1]), float(rf[1]))
            if roots[i, 1] < floor_y:
                roots[i, 1] = floor_y

    report["kinematics"] = motion_quality.evaluate_kinematics(times, roots, quats)
    clip_name = os.path.splitext(os.path.basename(video_path))[0] or "video_motion"
    return _build_glb(clip_name, times, roots, quats, quality=report)
