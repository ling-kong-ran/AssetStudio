"""Pluggable monocular video motion-capture backend protocol and adapters.

Provides:
- ``MediaPipePoseBackend`` (``mediapipe_3d_savgol``): lightweight CPU hip-relative mocap.
- ``GVHMRBackend`` (``gvhmr``): world-space metric 3D mocap adapter configured via
  ``ASSET_STUDIO_GVHMR_DIR`` / ``ASSET_STUDIO_GVHMR_CMD``, converting SMPL-22/SMPL-X
  world trajectories and local joint rotations into AssetStudio's canonical skeleton.

Strict contract: requesting an explicit backend that is unavailable or fails raises
``MocapBackendError`` and never silently downgrades to another backend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Literal, Protocol

import numpy as np

from .i18n import tr


class MocapBackendError(RuntimeError):
    """Explicit failure from a video mocap backend (no silent fallback)."""

    def __init__(self, message: str, *, backend: str, status_code: int = 503):
        super().__init__(message)
        self.backend = backend
        self.status_code = status_code


@dataclass
class VideoMocapResult:
    """Standardized output from any video mocap backend."""

    engine: str
    source_fps: float
    times: list[float]
    frames: list[dict[str, np.ndarray | None] | None]
    confidence: list[float]
    world_root_positions: np.ndarray | None = None
    foot_contacts: dict[str, np.ndarray] | None = None
    screen_support: list[tuple[float, float, float, float] | None] | None = None
    camera_mode: Literal["world", "fixed_camera", "hip_relative"] = "hip_relative"
    limited: bool = False
    extra_meta: dict[str, Any] = field(default_factory=dict)


class VideoMocapBackend(Protocol):
    id: str
    label: str

    def is_available(self) -> tuple[bool, str]:
        ...

    def extract(
        self,
        video_path: Path,
        *,
        max_seconds: float,
        max_fps: float,
        max_frames: int,
        max_dim: int,
        foot_lock: bool,
    ) -> VideoMocapResult:
        ...


# ---------------------------------------------------------------------------
# Pure-math SMPL-22 / SMPL-X -> Canonical JOINT_ORDER conversion
# ---------------------------------------------------------------------------

def _q_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _axis_angle_to_quat(aa: np.ndarray) -> np.ndarray:
    v = np.asarray(aa, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(v))
    if not math.isfinite(angle) or angle < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis = v / angle
    half = 0.5 * angle
    s = math.sin(half)
    return _q_norm(np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half)], dtype=np.float64))


def _mat3_to_quat(r: np.ndarray) -> np.ndarray:
    tr_v = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr_v > 0.0:
        s = math.sqrt(tr_v + 1.0) * 2.0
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


def _quat_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = _q_norm(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


# Basis transform from Z-up (x right, y forward, z up) to glTF Y-up (x right, y up, z forward).
_Z_UP_TO_Y_UP = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def _basis_change_quat(q: np.ndarray, basis: np.ndarray) -> np.ndarray:
    r = _quat_to_mat3(q)
    return _mat3_to_quat(basis @ r @ basis.T)


# SMPL-22 body_pose indices (0-based inside body_pose, i.e. SMPL joint_idx - 1):
#  0: L_Hip, 1: R_Hip, 2: Spine1, 3: L_Knee, 4: R_Knee, 5: Spine2,
#  6: L_Ankle, 7: R_Ankle, 8: Spine3, 9: L_Foot, 10: R_Foot, 11: Neck,
# 12: L_Collar, 13: R_Collar, 14: Head, 15: L_Shoulder, 16: R_Shoulder,
# 17: L_Elbow, 18: R_Elbow, 19: L_Wrist, 20: R_Wrist.
def smpl_to_canonical_frames(
    times: np.ndarray | list[float],
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray | None = None,
    *,
    source_fps: float = 30.0,
    rot_format: Literal["axis_angle", "quat_xyzw", "quat_wxyz"] = "axis_angle",
    up_axis: Literal["y", "z"] = "y",
    foot_contacts: dict[str, np.ndarray] | None = None,
    confidence: list[float] | np.ndarray | None = None,
    engine: str = "gvhmr",
    limited: bool = False,
) -> VideoMocapResult:
    """Deterministically convert SMPL-22/SMPL-X trajectories to canonical JOINT_ORDER frames."""
    if rot_format not in ("axis_angle", "quat_xyzw", "quat_wxyz"):
        raise MocapBackendError(
            f"Unsupported SMPL rot_format {rot_format!r}; allowed: axis_angle, quat_xyzw, quat_wxyz",
            backend=engine,
            status_code=422,
        )
    if up_axis not in ("y", "z"):
        raise MocapBackendError(
            f"Unsupported SMPL up_axis {up_axis!r}; allowed: y, z",
            backend=engine,
            status_code=422,
        )

    t_arr = np.asarray(times, dtype=np.float64).reshape(-1)
    n = len(t_arr)
    if n == 0:
        raise MocapBackendError("SMPL payload contains zero frames", backend=engine, status_code=422)

    g_arr = np.asarray(global_orient, dtype=np.float64)
    bp_arr = np.asarray(body_pose, dtype=np.float64)
    if rot_format == "axis_angle":
        g_arr = g_arr.reshape(n, 3)
        bp_arr = bp_arr.reshape(n, -1, 3)
    else:
        g_arr = g_arr.reshape(n, 4)
        bp_arr = bp_arr.reshape(n, -1, 4)
    if bp_arr.shape[1] < 21:
        raise MocapBackendError(
            f"SMPL body_pose requires at least 21 joints, got {bp_arr.shape[1]}",
            backend=engine,
            status_code=422,
        )

    def _to_q(val: np.ndarray) -> np.ndarray:
        if rot_format == "axis_angle":
            q = _axis_angle_to_quat(val)
        elif rot_format == "quat_wxyz":
            q = _q_norm(np.array([val[1], val[2], val[3], val[0]], dtype=np.float64))
        else:
            q = _q_norm(np.asarray(val, dtype=np.float64).reshape(4))
        if up_axis == "z":
            q = _basis_change_quat(q, _Z_UP_TO_Y_UP)
        return q

    world_roots: np.ndarray | None = None
    if transl is not None:
        tr_arr = np.asarray(transl, dtype=np.float64).reshape(n, 3)
        if not np.all(np.isfinite(tr_arr)):
            raise MocapBackendError("SMPL world translation contains non-finite values", backend=engine, status_code=422)
        if up_axis == "z":
            world_roots = (tr_arr @ _Z_UP_TO_Y_UP.T).copy()
        else:
            world_roots = tr_arr.copy()

    frames: list[dict[str, np.ndarray | None] | None] = []
    for i in range(n):
        if not (np.all(np.isfinite(g_arr[i])) and np.all(np.isfinite(bp_arr[i, :21]))):
            frames.append(None)
            continue
        q_root = _to_q(g_arr[i])
        jb = [_to_q(bp_arr[i, j]) for j in range(21)]
        frames.append(
            {
                "Hips": q_root,
                "Spine": jb[2],
                # Compose SMPL Spine2 (5) + Spine3 (8) into canonical Chest
                "Chest": _q_norm(_q_mul(jb[5], jb[8])),
                "Neck": jb[11],
                "Head": jb[14],
                # Compose collar + shoulder so arm posture matches SMPL world frame
                "LeftUpperArm": _q_norm(_q_mul(jb[12], jb[15])),
                "LeftLowerArm": jb[17],
                "LeftHand": jb[19],
                "RightUpperArm": _q_norm(_q_mul(jb[13], jb[16])),
                "RightLowerArm": jb[18],
                "RightHand": jb[20],
                "LeftUpperLeg": jb[0],
                "LeftLowerLeg": jb[3],
                "LeftFoot": jb[6],
                "RightUpperLeg": jb[1],
                "RightLowerLeg": jb[4],
                "RightFoot": jb[7],
            }
        )

    if confidence is not None:
        conf_arr = np.clip(np.asarray(confidence, dtype=np.float64).reshape(n), 0.0, 1.0)
        conf_list = [float(x) if frames[i] is not None else 0.0 for i, x in enumerate(conf_arr)]
    else:
        conf_list = [1.0 if f is not None else 0.0 for f in frames]

    parsed_contacts: dict[str, np.ndarray] | None = None
    if foot_contacts:
        parsed_contacts = {}
        for k in ("left_foot", "right_foot"):
            if k in foot_contacts and foot_contacts[k] is not None:
                arr = np.asarray(foot_contacts[k], dtype=np.float64).reshape(-1)
                if len(arr) == n:
                    parsed_contacts[k] = np.clip(arr, 0.0, 1.0)

    return VideoMocapResult(
        engine=engine,
        source_fps=float(source_fps),
        times=[float(x) for x in t_arr],
        frames=frames,
        confidence=conf_list,
        world_root_positions=world_roots,
        foot_contacts=parsed_contacts or None,
        screen_support=None,
        camera_mode="world" if world_roots is not None else "hip_relative",
        limited=limited,
    )


# ---------------------------------------------------------------------------
# Built-in Backends
# ---------------------------------------------------------------------------


class MediaPipePoseBackend:
    """Lightweight CPU video mocap via OpenCV + MediaPipe Pose."""

    id = "mediapipe_3d_savgol"
    label = "MediaPipe 3D Pose (CPU)"

    def is_available(self) -> tuple[bool, str]:
        has_cv2 = importlib.util.find_spec("cv2") is not None
        has_mp = importlib.util.find_spec("mediapipe") is not None
        if has_cv2 and has_mp:
            return True, tr("已就绪")
        return False, tr("缺少视频姿态提取依赖，请安装 opencv-python 与 mediapipe==0.10.21")

    def extract(
        self,
        video_path: Path,
        *,
        max_seconds: float,
        max_fps: float,
        max_frames: int,
        max_dim: int,
        foot_lock: bool,
    ) -> VideoMocapResult:
        from . import motion_engine, motion_quality

        try:
            import cv2
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                tr("缺少视频姿态提取依赖，请安装 opencv-python 与 mediapipe==0.10.21")
            ) from exc
        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "pose"):
            raise RuntimeError(tr("当前 mediapipe 缺少 solutions.pose 接口，请确认版本为 0.10.21"))

        vp = os.fspath(video_path)
        cap = cv2.VideoCapture(vp)
        if not cap.isOpened():
            cap.release()
            raise ValueError(tr("无法打开或解码视频文件：{video_path}", video_path=vp))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        src_fps = 30.0 if (not math.isfinite(src_fps) or src_fps <= 0.1) else min(src_fps, 240.0)
        target_fps = min(src_fps, max_fps)
        max_src = math.ceil(src_fps * max_seconds)

        pose = None
        confidence: list[float] = []
        support: list[tuple[float, float, float, float] | None] = []
        first_stamp = 0.0
        last_sample = 0
        limited = False
        raw_times: list[float] = []
        raw_frames: list[dict[str, np.ndarray | None] | None] = []
        try:
            pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            src_i = 0
            while src_i < max_src and len(raw_frames) < max_frames:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if src_i >= round(len(raw_frames) * src_fps / target_fps):
                    stamp = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) * 0.001
                    if not raw_times:
                        first_stamp = stamp if math.isfinite(stamp) else 0.0
                        t = 0.0
                    else:
                        t = stamp - first_stamp
                        if not math.isfinite(t) or t <= raw_times[-1] + 1e-4:
                            t = raw_times[-1] + (src_i - last_sample) / src_fps
                    if t >= max_seconds:
                        limited = True
                        break
                    last_sample = src_i
                    h, w = frame.shape[:2]
                    if max(h, w) > max_dim:
                        sc = max_dim / float(max(h, w))
                        frame = cv2.resize(
                            frame,
                            (max(2, int(w * sc)), max(2, int(h * sc))),
                            interpolation=cv2.INTER_AREA,
                        )
                    res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    wl = res.pose_world_landmarks
                    solved: dict[str, np.ndarray | None] | None = None
                    certainty = 0.0
                    if wl is not None and len(wl.landmark) >= 33:
                        pts = np.array(
                            [[lm.x, -lm.y, -lm.z] for lm in wl.landmark[:33]],
                            dtype=np.float64,
                        )
                        vis = np.array(
                            [float(getattr(lm, "visibility", 0.0)) for lm in wl.landmark[:33]],
                            dtype=np.float64,
                        )
                        vis = np.clip(np.where(np.isfinite(vis), vis, 0.0), 0.0, 1.0)
                        screen = getattr(getattr(res, "pose_landmarks", None), "landmark", ())
                        if len(screen) >= 33:
                            for j, point in enumerate(screen[:33]):
                                if not (0.0 <= point.x <= 1.0 and 0.0 <= point.y <= 1.0):
                                    vis[j] = 0.0
                        core = vis[[11, 12, 23, 24]]
                        certainty = float(core.mean())
                        torso_len = float(
                            np.linalg.norm(0.5 * (pts[11] + pts[12]) - 0.5 * (pts[23] + pts[24]))
                        )
                        if (
                            np.all(np.isfinite(pts))
                            and float(core.mean()) >= 0.5
                            and int((core >= 0.45).sum()) >= 3
                            and torso_len >= 0.1
                        ):
                            solved = motion_engine._solve_frame(pts, vis)
                    raw_times.append(t)
                    raw_frames.append(solved)
                    confidence.append(certainty)
                    support.append(motion_quality.screen_support(res) if solved and foot_lock else None)
                src_i += 1
            else:
                limited = True
        finally:
            cap.release()
            if pose is not None:
                pose.close()

        return VideoMocapResult(
            engine="mediapipe-pose",
            source_fps=src_fps,
            times=raw_times,
            frames=raw_frames,
            confidence=confidence,
            world_root_positions=None,
            foot_contacts=None,
            screen_support=support,
            camera_mode="fixed_camera" if foot_lock else "hip_relative",
            limited=limited,
        )


class GVHMRBackend:
    """World-space 3D monocular mocap backend (GVHMR / SMPL world trajectory CLI contract).

    Discovery order (explicit env config only):
    1. ``ASSET_STUDIO_GVHMR_CMD``: command line accepting
       ``--video <path> --output <out.npz|out.json> --max-seconds <f> --max-fps <f>``.
    2. ``ASSET_STUDIO_GVHMR_DIR``: directory containing ``adapter.json`` (``{"command": [...]}``)
       or ``infer.py`` (invoked via ``ASSET_STUDIO_GVHMR_PYTHON`` or current Python).
    """

    id = "gvhmr"
    label = "GVHMR 3D World Mocap"

    def _resolve_command(self) -> tuple[list[str] | None, str]:
        cmd_env = (os.environ.get("ASSET_STUDIO_GVHMR_CMD") or "").strip()
        if cmd_env:
            return shlex.split(cmd_env, posix=(os.name != "nt")), tr("已就绪")

        gvhmr_dir_raw = (os.environ.get("ASSET_STUDIO_GVHMR_DIR") or "").strip()
        if not gvhmr_dir_raw:
            return None, tr("未配置 GVHMR 世界坐标动捕目录 (ASSET_STUDIO_GVHMR_DIR)")
        gvhmr_dir = Path(gvhmr_dir_raw)
        if not gvhmr_dir.is_dir():
            return None, tr("未配置 GVHMR 世界坐标动捕目录 (ASSET_STUDIO_GVHMR_DIR)")

        manifest = gvhmr_dir / "adapter.json"
        if manifest.is_file():
            try:
                cfg = json.loads(manifest.read_text(encoding="utf-8"))
                cmd = cfg.get("command")
                if isinstance(cmd, list) and cmd and all(isinstance(x, str) for x in cmd):
                    resolved = [
                        str((gvhmr_dir / tok).resolve()) if tok.startswith("./") else tok
                        for tok in cmd
                    ]
                    return resolved, tr("已就绪")
            except (ValueError, OSError) as exc:
                return None, f"Invalid GVHMR adapter.json: {exc}"

        has_torch = importlib.util.find_spec("torch") is not None
        py_exe = (os.environ.get("ASSET_STUDIO_GVHMR_PYTHON") or "").strip() or sys.executable
        infer_py = gvhmr_dir / "infer.py"
        if infer_py.is_file() and (has_torch or bool(os.environ.get("ASSET_STUDIO_GVHMR_PYTHON"))):
            return [py_exe, str(infer_py)], tr("已就绪")

        if not has_torch and not os.environ.get("ASSET_STUDIO_GVHMR_PYTHON"):
            return None, tr("未检测到 PyTorch")
        if not infer_py.is_file():
            return None, tr("GVHMR 目录缺少 infer.py 或 adapter.json")
        return None, tr("未配置 GVHMR 世界坐标动捕目录 (ASSET_STUDIO_GVHMR_DIR)")

    def is_available(self) -> tuple[bool, str]:
        cmd, reason = self._resolve_command()
        return (cmd is not None), reason

    def extract(
        self,
        video_path: Path,
        *,
        max_seconds: float,
        max_fps: float,
        max_frames: int,
        max_dim: int,
        foot_lock: bool,
    ) -> VideoMocapResult:
        _ = (max_frames, max_dim, foot_lock)
        cmd, reason = self._resolve_command()
        if cmd is None:
            raise MocapBackendError(reason, backend=self.id, status_code=503)

        timeout_s = float(os.environ.get("ASSET_STUDIO_GVHMR_TIMEOUT") or "300")
        with tempfile.TemporaryDirectory(prefix="as_gvhmr_") as tmp_str:
            tmp = Path(tmp_str)
            out_path = tmp / "gvhmr_output.npz"
            full_cmd = [
                *cmd,
                "--video",
                str(video_path),
                "--output",
                str(out_path),
                "--max-seconds",
                str(float(max_seconds)),
                "--max-fps",
                str(float(max_fps)),
            ]
            try:
                proc = subprocess.run(
                    full_cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise MocapBackendError(
                    f"GVHMR mocap timed out after {timeout_s:.0f}s",
                    backend=self.id,
                    status_code=504,
                ) from exc
            except OSError as exc:
                raise MocapBackendError(
                    f"Failed to launch GVHMR backend: {exc}",
                    backend=self.id,
                    status_code=503,
                ) from exc

            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "")[-600:]
                raise MocapBackendError(
                    f"GVHMR backend exited with code {proc.returncode}: {tail}",
                    backend=self.id,
                    status_code=502,
                )

            json_fallback = out_path.with_suffix(".json")
            if out_path.is_file():
                return self._parse_output(out_path)
            if json_fallback.is_file():
                return self._parse_output(json_fallback)
            raise MocapBackendError(
                "GVHMR backend completed without writing an output NPZ/JSON file",
                backend=self.id,
                status_code=502,
            )

    def _parse_output(self, path: Path) -> VideoMocapResult:
        from . import motion_engine

        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
        else:
            with np.load(path, allow_pickle=False) as npz:
                payload = {k: npz[k] for k in npz.files}

        if "times" in payload:
            times = np.asarray(payload["times"], dtype=np.float64).reshape(-1)
            source_fps = float(
                payload.get("fps", 1.0 / max(float(np.median(np.diff(times))), 1e-4) if len(times) > 1 else 30.0)
            )
        else:
            source_fps = float(payload.get("fps", 30.0))
            if "global_orient" in payload:
                n = len(payload["global_orient"])
            elif "roots" in payload:
                n = len(payload["roots"])
            else:
                raise MocapBackendError("GVHMR output missing times/frames", backend=self.id, status_code=502)
            times = np.arange(n, dtype=np.float64) / max(source_fps, 1.0)

        contacts: dict[str, np.ndarray] = {}
        if isinstance(payload.get("foot_contacts"), dict):
            for k in ("left_foot", "right_foot"):
                if k in payload["foot_contacts"]:
                    contacts[k] = np.asarray(payload["foot_contacts"][k], dtype=np.float64)
        else:
            for key, canon in (("left_foot_contact", "left_foot"), ("right_foot_contact", "right_foot")):
                if key in payload:
                    contacts[canon] = np.asarray(payload[key], dtype=np.float64)

        conf = payload.get("confidence")
        if "global_orient" in payload and "body_pose" in payload:
            raw_fmt = payload.get("rot_format", "axis_angle")
            if isinstance(raw_fmt, np.ndarray):
                raw_fmt = str(raw_fmt.item())
            if raw_fmt not in ("axis_angle", "quat_xyzw", "quat_wxyz"):
                raise MocapBackendError(
                    f"GVHMR returned unsupported rot_format {raw_fmt!r}; allowed: axis_angle, quat_xyzw, quat_wxyz",
                    backend=self.id,
                    status_code=502,
                )
            raw_up = payload.get("up_axis", "y")
            if isinstance(raw_up, np.ndarray):
                raw_up = str(raw_up.item())
            if raw_up not in ("y", "z"):
                raise MocapBackendError(
                    f"GVHMR returned unsupported up_axis {raw_up!r}; allowed: y, z",
                    backend=self.id,
                    status_code=502,
                )
            return smpl_to_canonical_frames(
                times,
                np.asarray(payload["global_orient"], dtype=np.float64),
                np.asarray(payload["body_pose"], dtype=np.float64),
                np.asarray(payload["transl"], dtype=np.float64) if "transl" in payload else None,
                source_fps=source_fps,
                rot_format=raw_fmt,
                up_axis=raw_up,
                foot_contacts=contacts or None,
                confidence=conf,
                engine="gvhmr",
            )

        # Direct canonical JOINT_ORDER payload: {"quats": {joint: (N,4)}, "roots": (N,3)}
        quats_map = payload.get("quats")
        if isinstance(quats_map, dict):
            n = len(times)
            frames: list[dict[str, np.ndarray | None] | None] = []
            for i in range(n):
                frame: dict[str, np.ndarray | None] = {}
                for j in motion_engine.JOINT_ORDER:
                    arr = quats_map.get(j)
                    frame[j] = _q_norm(np.asarray(arr[i], dtype=np.float64)) if arr is not None else None
                frames.append(frame)
            roots = (
                np.asarray(payload["roots"], dtype=np.float64).reshape(n, 3)
                if "roots" in payload and payload["roots"] is not None
                else None
            )
            conf_list = (
                [float(x) for x in np.clip(np.asarray(conf, dtype=np.float64).reshape(n), 0.0, 1.0)]
                if conf is not None
                else [1.0] * n
            )
            return VideoMocapResult(
                engine="gvhmr",
                source_fps=source_fps,
                times=[float(x) for x in times],
                frames=frames,
                confidence=conf_list,
                world_root_positions=roots,
                foot_contacts=contacts or None,
                screen_support=None,
                camera_mode="world" if roots is not None else "hip_relative",
                limited=False,
            )

        raise MocapBackendError(
            "GVHMR output must include either (global_orient, body_pose) or canonical quats",
            backend=self.id,
            status_code=502,
        )


# ---------------------------------------------------------------------------
# Explicit Backend Registry
# ---------------------------------------------------------------------------

_BACKENDS: dict[str, VideoMocapBackend] = {
    MediaPipePoseBackend.id: MediaPipePoseBackend(),
    GVHMRBackend.id: GVHMRBackend(),
}


def register_backend(backend: VideoMocapBackend) -> None:
    _BACKENDS[backend.id] = backend


def unregister_backend(backend_id: str) -> None:
    _BACKENDS.pop(backend_id, None)


def get_backend(backend_id: str) -> VideoMocapBackend | None:
    return _BACKENDS.get(backend_id)


def list_backends() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for bid, backend in _BACKENDS.items():
        ok, reason = backend.is_available()
        items.append(
            {
                "id": bid,
                "label": backend.label,
                "available": ok,
                "reason": reason,
            }
        )
    return items


def active_backend_id() -> str:
    env_choice = (os.environ.get("ASSET_STUDIO_MOCAP_BACKEND") or "").strip().lower()
    if env_choice and env_choice in _BACKENDS:
        ok, _ = _BACKENDS[env_choice].is_available()
        if ok:
            return env_choice
    return MediaPipePoseBackend.id


def resolve_backend(backend: str = "auto", root_motion_mode: str = "auto") -> VideoMocapBackend:
    """Resolve explicit video mocap backend without silent fallback. The path a person really walked ("world") comes from
    GVHMR alone: the light capture sees the pose, not the place."""
    world = root_motion_mode == "world"
    choice = (backend or "auto").strip().lower()
    if choice == "auto":
        choice = (os.environ.get("ASSET_STUDIO_MOCAP_BACKEND") or "").strip().lower() or (
            GVHMRBackend.id if world else MediaPipePoseBackend.id)

    impl = _BACKENDS.get(choice)
    if impl is None:
        known = ", ".join(sorted(_BACKENDS.keys()))
        raise MocapBackendError(
            f"Unknown video mocap backend {choice!r}; available: {known}",
            backend=choice,
            status_code=422,
        )
    if world and choice == MediaPipePoseBackend.id:
        raise MocapBackendError(tr(
            "轻量动捕（MediaPipe）看不出人物在场景里实际走过的路线，保留真实位移（world）要用 GVHMR：请把动捕后端改为 gvhmr，"
            "并用环境变量 {folder} 或 {command} 指定它的位置。", folder="ASSET_STUDIO_GVHMR_DIR", command="ASSET_STUDIO_GVHMR_CMD",
        ), backend=choice, status_code=503)
    if choice != MediaPipePoseBackend.id:
        ok, reason = impl.is_available()
        if not ok:
            if world:
                reason = tr("保留真实位移（world）要用 GVHMR 动捕：{reason}。请用环境变量 {folder} 或 {command} 指定它的位置。",
                            reason=reason, folder="ASSET_STUDIO_GVHMR_DIR", command="ASSET_STUDIO_GVHMR_CMD")
            raise MocapBackendError(reason, backend=choice, status_code=503)
    return impl
