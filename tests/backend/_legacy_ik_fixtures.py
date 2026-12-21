"""Test-only semantic IK pose fixtures moved out of core_daemon/motion_library.py."""
from __future__ import annotations

from typing import Any

_FY = 0.05
_IDLE_LF = [0.13, _FY, 0.08]
_IDLE_RF = [-0.14, _FY, -0.06]


def staff_idle_pose(breath: float = 0.0) -> dict[str, Any]:
    """Staggered stance holding a vertical staff (test fixture)."""
    return {
        "crouch": 0.025 + 0.012 * breath,
        "hip_shift": [-0.01 * breath, 0.01 + 0.008 * breath],
        "hips_rot": [0, -10 + 2 * breath, 0],
        "spine_rot": [2.0 + 1.5 * breath, -3, 0],
        "chest_rot": [2.0 + 2.0 * breath, -3, 0],
        "neck_rot": [-2.0 - breath, 6, 0],
        "head_rot": [-2.0 - breath, 6, 0],
        "left_foot_pos": _IDLE_LF,
        "right_foot_pos": _IDLE_RF,
        "right_hand": {
            "pos": [-0.25, 1.13 + 0.018 * breath, 0.24],
            "pole": [-0.30, 0.90, -0.32],
            "grip_axis": [0.0, 0.995, 0.08],
            "max_wrist_deg": 20.0,
        },
        "left_hand": {
            "pos": [0.27, 0.95 + 0.015 * breath, 0.14],
            "pole": [0.36, 0.90, -0.32],
            "grip_axis": [0.0, 0.42, 0.91],
            "max_wrist_deg": 16.0,
        },
    }


def casual_idle_pose(phase: float = 0.0, sway: float = 0.0) -> dict[str, Any]:
    return {
        "crouch": 0.015 + 0.008 * phase,
        "hip_shift": [0.018 * sway, 0.005 * phase],
        "hips_rot": [0.0, -4.0 + 3.0 * sway, -1.8 * sway],
        "spine_rot": [1.0 + 1.2 * phase, 1.5 * sway, 1.0 * sway],
        "chest_rot": [1.2 + 1.6 * phase, 2.0 * sway, 0.8 * sway],
        "neck_rot": [-0.8 * phase, -2.5 * sway, 0.0],
        "head_rot": [-1.0 * phase, -3.5 * sway, 1.2 * sway],
        "left_foot_pos": [0.11, _FY, 0.03],
        "right_foot_pos": [-0.11, _FY, -0.02],
        "left_hand": {"pos": [0.23 + 0.01 * sway, 0.82 + 0.012 * phase, 0.04], "pole": [0.34, 1.00, -0.22]},
        "right_hand": {"pos": [-0.23 + 0.01 * sway, 0.82 + 0.012 * phase, 0.04], "pole": [-0.34, 1.00, -0.22]},
    }


def wave_pose(swing: float) -> dict[str, Any]:
    return {
        "crouch": 0.015, "hip_shift": [0.02, 0.01], "hips_rot": [0.0, -6.0, -2.0],
        "spine_rot": [0.0, 2.0, 1.5], "chest_rot": [-1.5, 4.0, 2.0],
        "neck_rot": [-1.0, 2.0, -2.0], "head_rot": [-2.0, 4.0, -4.0 + 2.0 * swing],
        "left_foot_pos": [0.12, _FY, 0.04], "right_foot_pos": [-0.11, _FY, -0.02],
        "right_hand": {"pos": [-0.30 - 0.11 * swing, 1.56 + 0.03 * abs(swing), 0.22], "pole": [-0.46, 1.20, -0.06]},
        "left_hand": {"pos": [0.22, 0.84, 0.05], "pole": [0.34, 1.00, -0.20]},
    }


def legacy_ik_plan(name: str, duration: float, *, wave: bool = False) -> dict[str, Any]:
    dur = max(1.2, float(duration))
    if wave:
        return {
            "name": name,
            "fps": 30,
            "duration": dur,
            "keyframes": [
                {"time": 0.0, "pose": casual_idle_pose(0.0, 0.0)},
                {"time": dur * 0.22, "ease": "smooth", "pose": wave_pose(-0.8)},
                {"time": dur * 0.42, "ease": "smooth", "pose": wave_pose(1.0)},
                {"time": dur * 0.62, "ease": "smooth", "pose": wave_pose(-0.9)},
                {"time": dur * 0.80, "ease": "smooth", "pose": wave_pose(0.8)},
                {"time": dur, "ease": "smooth", "pose": casual_idle_pose(0.0, 0.0)},
            ],
        }
    return {
        "name": name,
        "fps": 30,
        "duration": dur,
        "keyframes": [
            {"time": 0.0, "pose": casual_idle_pose(0.0, 0.0)},
            {"time": dur * 0.5, "ease": "smooth", "pose": casual_idle_pose(1.0, 0.6)},
            {"time": dur, "ease": "smooth", "pose": casual_idle_pose(0.0, 0.0)},
        ],
    }
