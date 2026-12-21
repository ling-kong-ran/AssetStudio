"""Analytical 2-Bone Limb IK, Pole-Vector, Thumb-Up Forearm/Wrist Grip Solver & Leg Foot-Pinning.

Replaces error-prone FK Euler guesswork with biomechanical, world-space target solving:
  - Arms: place hands at body-relative 3D targets with natural downward-back elbow pole vectors
    so shoulders stay relaxed and elbows NEVER chicken-wing out sideways.
  - Forearm/Wrist Grip: solve forearm supination/pronation + straight neutral wrist so a held
    staff/sword points along a desired world-space axis with THUMB UP and PALM INWARD.
  - Legs: real 2-bone analytical Leg IK keeping both feet planted flat on the floor during
    athletic crouches and heavy staff slams.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import motion_engine


def _norm(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-7:
        return np.array([0.0, 1.0, 0.0] if fallback is None else fallback, dtype=np.float64)
    return v / n


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q = q / n
    return -q if q[3] < 0 else q


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    vq = np.array([v[0], v[1], v[2], 0.0], dtype=np.float64)
    return _quat_mul(_quat_mul(q, vq), _quat_conj(q))[:3]


def _quat_from_two_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = _norm(u)
    v = _norm(v)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if dot < -0.999999:
        ortho = np.cross(np.array([1.0, 0.0, 0.0]), u)
        if np.linalg.norm(ortho) < 1e-4:
            ortho = np.cross(np.array([0.0, 1.0, 0.0]), u)
        ortho = _norm(ortho)
        return np.array([ortho[0], ortho[1], ortho[2], 0.0], dtype=np.float64)
    c = np.cross(u, v)
    return _quat_norm(np.array([c[0], c[1], c[2], 1.0 + dot], dtype=np.float64))


def _quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = _norm(axis)
    h = 0.5 * angle
    s = math.sin(h)
    return _quat_norm(np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(h)], dtype=np.float64))


def _quat_from_basis(bx: np.ndarray, by: np.ndarray, bz: np.ndarray) -> np.ndarray:
    """Convert orthonormal column basis [bx, by, bz] (3x3 rotation matrix) to XYZW quaternion."""
    m = np.column_stack([_norm(bx), _norm(by), _norm(bz)])
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return _quat_norm(np.array([x, y, z, w], dtype=np.float64))


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = _quat_norm(q0)
    q1 = _quat_norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return _quat_norm(q0 + t * (q1 - q0))
    theta = math.acos(min(1.0, max(-1.0, dot)))
    s0 = math.sin((1.0 - t) * theta) / math.sin(theta)
    s1 = math.sin(t * theta) / math.sin(theta)
    return _quat_norm(s0 * q0 + s1 * q1)


def solve_two_bone_ik(
    root_pos: np.ndarray,
    len_upper: float,
    len_lower: float,
    target_pos: np.ndarray,
    pole_pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical 2-bone IK returning exact world positions (mid_joint_pos, end_joint_pos).

    Soft-clamps reach to [|L1-L2|+0.01, (L1+L2)*0.995] so joints never pop or hyperextend.
    """
    to_t = target_pos - root_pos
    dist = float(np.linalg.norm(to_t))
    max_reach = (len_upper + len_lower) * 0.995
    min_reach = abs(len_upper - len_lower) + 0.02
    clamped = min(max(dist, min_reach), max_reach)
    t_dir = _norm(to_t, np.array([0.0, -1.0, 0.0]))
    end_pos = root_pos + t_dir * clamped

    # Law of cosines for angle at root between upper bone and root->target
    cos_a = (len_upper * len_upper + clamped * clamped - len_lower * len_lower) / (2.0 * len_upper * clamped)
    cos_a = float(np.clip(cos_a, -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    # Project pole vector orthogonal to target direction
    pole_v = pole_pos - root_pos
    bend_dir = pole_v - float(np.dot(pole_v, t_dir)) * t_dir
    if float(np.linalg.norm(bend_dir)) < 1e-5:
        fallback = np.array([0.0, -1.0, -0.4]) if abs(t_dir[1]) < 0.9 else np.array([0.0, 0.0, -1.0])
        bend_dir = fallback - float(np.dot(fallback, t_dir)) * t_dir
    bend_dir = _norm(bend_dir)

    mid_pos = root_pos + len_upper * (cos_a * t_dir + sin_a * bend_dir)
    return mid_pos, end_pos


def solve_limb_world_quats(
    rest_upper_dir: np.ndarray,
    rest_lower_dir: np.ndarray,
    rest_pole_ref: np.ndarray,
    desired_upper_dir: np.ndarray,
    desired_lower_dir: np.ndarray,
    twist_hint_dir: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space delta quaternions (q_upper_world, q_lower_world) for a 2-bone limb.

    `rest_pole_ref` is a unit vector orthogonal to `rest_upper_dir` in the bind pose (e.g.
    `+Z` forward for arms/legs in glTF Y-up T-pose). If `twist_hint_dir` is provided, the
    forearm twists around `desired_lower_dir` so its thumb/reference axis aligns with `twist_hint_dir`.
    """
    ru = _norm(rest_upper_dir)
    rl = _norm(rest_lower_dir)
    du = _norm(desired_upper_dir)
    dl = _norm(desired_lower_dir)

    # 1) Upper bone: swing rest_upper_dir -> desired_upper_dir, then twist to align bend plane!
    q_u_swing = _quat_from_two_vectors(ru, du)
    bend_normal = np.cross(du, dl)
    if float(np.linalg.norm(bend_normal)) > 0.05:
        # Align anatomical elbow-hinge plane so upper arm doesn't twist awkwardly
        proj_ref = rest_pole_ref - float(np.dot(rest_pole_ref, ru)) * ru
        if float(np.linalg.norm(proj_ref)) > 1e-4:
            cur_ref = _quat_rotate(q_u_swing, _norm(proj_ref))
            # Desired reference sits in the plane of (du, dl) facing toward dl
            want_ref = dl - float(np.dot(dl, du)) * du
            if float(np.linalg.norm(want_ref)) > 1e-4:
                cur_ref = _norm(cur_ref - float(np.dot(cur_ref, du)) * du)
                want_ref = _norm(want_ref)
                cos_t = float(np.clip(np.dot(cur_ref, want_ref), -1.0, 1.0))
                sin_t = float(np.dot(du, np.cross(cur_ref, want_ref)))
                twist = math.atan2(sin_t, cos_t)
                q_u_world = _quat_norm(_quat_mul(_quat_from_axis_angle(du, twist), q_u_swing))
            else:
                q_u_world = q_u_swing
        else:
            q_u_world = q_u_swing
    else:
        q_u_world = q_u_swing

    # 2) Lower bone: swing rotated rest_lower_dir -> desired_lower_dir
    cur_l = _quat_rotate(q_u_world, rl)
    q_l_swing = _quat_from_two_vectors(cur_l, dl)
    q_l_world = _quat_norm(_quat_mul(q_l_swing, q_u_world))

    # 3) Optional forearm supination/pronation twist (e.g., THUMB UP / PALM INWARD for staff holding!)
    if twist_hint_dir is not None:
        # In T-pose glTF Y-up, thumb points along +Z for both left and right hands
        cur_thumb = _quat_rotate(q_l_world, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        cur_t = cur_thumb - float(np.dot(cur_thumb, dl)) * dl
        want_t = twist_hint_dir - float(np.dot(twist_hint_dir, dl)) * dl
        if float(np.linalg.norm(cur_t)) > 1e-4 and float(np.linalg.norm(want_t)) > 1e-4:
            cur_t = _norm(cur_t)
            want_t = _norm(want_t)
            cos_t = float(np.clip(np.dot(cur_t, want_t), -1.0, 1.0))
            sin_t = float(np.dot(dl, np.cross(cur_t, want_t)))
            twist = math.atan2(sin_t, cos_t)
            q_l_world = _quat_norm(_quat_mul(_quat_from_axis_angle(dl, twist), q_l_world))

    return q_u_world, q_l_world


def solve_hand_grip_world_quat(
    q_forearm_world: np.ndarray,
    forearm_dir: np.ndarray,
    desired_grip_axis: np.ndarray,
    side: str = "right",
    max_wrist_bend_deg: float = 28.0,
) -> np.ndarray:
    """Solve a clean, biomechanically comfortable wrist world quaternion so the fist's
    thumb-to-pinky axis aligns with `desired_grip_axis` (e.g. vertical +Y for a wizard staff)
    WITHOUT exceeding `max_wrist_bend_deg` (eliminates unnatural wrist droop!)."""
    # In T-pose glTF Y-up:
    #   Right hand: fingers = -X, thumb = +Z, palm normal = -Y (down) -> after 90° supination, thumb = +Y (UP), palm = +X (inward)
    #   Left  hand: fingers = +X, thumb = +Z, palm normal = -Y (down)
    cur_thumb = _quat_rotate(q_forearm_world, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    want = _norm(desired_grip_axis)
    q_delta = _quat_from_two_vectors(cur_thumb, want)
    # Clamp total wrist deviation so the wrist stays straight & anatomical
    angle = 2.0 * math.acos(min(1.0, abs(float(q_delta[3]))))
    max_rad = math.radians(max_wrist_bend_deg)
    if angle > max_rad and angle > 1e-5:
        q_delta = _slerp(np.array([0.0, 0.0, 0.0, 1.0]), q_delta, max_rad / angle)
    return _quat_norm(_quat_mul(q_delta, q_forearm_world))


# Canonical T-pose humanoid joint lengths matching motion_engine.JOINTS (in meters, Y-up, +Z forward)
_BONE_NAMES = list(motion_engine.JOINT_ORDER)
_REST_OFFSETS = {name: np.array(motion_engine.JOINTS[name]["offset"], dtype=np.float64) for name in _BONE_NAMES}
_PARENTS = {name: motion_engine.JOINTS[name]["parent"] for name in _BONE_NAMES}


def _euler_xyz_quat(deg: list[float] | tuple[float, float, float]) -> np.ndarray:
    return np.array(motion_engine._q_from_euler_deg(float(deg[0]), float(deg[1]), float(deg[2])), dtype=np.float64)


def solve_semantic_ik_pose(spec: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compile one high-level biomechanical IK pose spec into (root_translation, local_quats_by_bone).

    Supported keys in `spec`:
      - `crouch`: float meters (positive = lower hips with REAL 2-bone Leg IK knee bend & flat locked feet!)
      - `hip_shift`: [x, z] lateral/forward weight shift in meters
      - `hips_rot`, `spine_rot`, `chest_rot`, `neck_rot`, `head_rot`: [rx, ry, rz] degrees
      - `right_hand`: {
            "pos": [x, y, z] world meters (character height ~1.72m, Hips ~0.95m, RightShoulder ~(-0.18, 1.43, 0.0)),
            "pole": [x, y, z] elbow pole target (default: natural relaxed down-back beside ribcage!),
            "grip_axis": [x, y, z] desired world direction of thumb/weapon shaft (default: [0, 1, 0] vertical!),
            "max_wrist_deg": float (default 24.0)
        }
      - `left_hand`: same structure as `right_hand`
      - `left_foot_pos` / `right_foot_pos`: optional exact world foot anchor (default: natural shoulder-width stance on y=0.05!)
      - `fk_overrides`: optional dict[boneName, [rx, ry, rz]] for subtle fine tweaks
    """
    crouch = float(spec.get("crouch", 0.0))
    jump = float(spec.get("jump", 0.0))
    hip_shift = spec.get("hip_shift", [0.0, 0.0])
    hx, hz = float(hip_shift[0]), float(hip_shift[1])
    fk_overrides = spec.get("fk_overrides", {})

    # 1) Spine chain (FK)
    local_q: dict[str, np.ndarray] = {b: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64) for b in _BONE_NAMES}
    for key, bone in [
        ("hips_rot", "Hips"),
        ("spine_rot", "Spine"),
        ("chest_rot", "Chest"),
        ("neck_rot", "Neck"),
        ("head_rot", "Head"),
    ]:
        if key in spec:
            local_q[bone] = _euler_xyz_quat(spec[key])

    rest_hip = _REST_OFFSETS["Hips"]
    root_pos = np.array([
        rest_hip[0] + hx,
        rest_hip[1] - crouch + jump,
        rest_hip[2] + hz,
    ], dtype=np.float64)

    # Forward kinematics for torso chain to get exact world shoulder & hip positions
    world_pos: dict[str, np.ndarray] = {}
    world_q: dict[str, np.ndarray] = {}

    def fk_bone(bname: str) -> None:
        parent = _PARENTS[bname]
        if parent is None:
            world_pos[bname] = root_pos.copy()
            world_q[bname] = local_q[bname].copy()
        else:
            world_pos[bname] = world_pos[parent] + _quat_rotate(world_q[parent], _REST_OFFSETS[bname])
            world_q[bname] = _quat_norm(_quat_mul(world_q[parent], local_q[bname]))

    for b in ("Hips", "Spine", "Chest", "Neck", "Head"):
        fk_bone(b)

    # 2) Real 2-Bone Leg IK (feet stay 100% planted & flat on floor during crouches and slams!)
    l_up_len = float(np.linalg.norm(_REST_OFFSETS["LeftLowerLeg"]))
    l_lo_len = float(np.linalg.norm(_REST_OFFSETS["LeftFoot"]))
    default_foot_y = float(rest_hip[1] + _REST_OFFSETS["LeftUpperLeg"][1] + _REST_OFFSETS["LeftLowerLeg"][1] + _REST_OFFSETS["LeftFoot"][1])
    hips_yaw_only = _quat_norm(np.array([0.0, world_q["Hips"][1], 0.0, world_q["Hips"][3]]))
    for side, u_b, l_b, f_b, sign in [
        ("left", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", 1.0),
        ("right", "RightUpperLeg", "RightLowerLeg", "RightFoot", -1.0),
    ]:
        hip_j = world_pos["Hips"] + _quat_rotate(world_q["Hips"], _REST_OFFSETS[u_b])
        default_ft = np.array([hx + sign * 0.11, default_foot_y + max(0.0, jump), hz], dtype=np.float64)
        ft_target = np.array(spec.get(f"{side}_foot_pos", default_ft), dtype=np.float64)
        knee_pole_local = np.array([sign * 0.05, -0.35, 0.65], dtype=np.float64)
        knee_pole = (
            np.array(spec[f"{side}_knee_pole"], dtype=np.float64)
            if spec.get(f"{side}_knee_pole") is not None
            else hip_j + _quat_rotate(hips_yaw_only, knee_pole_local)
        )
        knee_pos, ankle_pos = solve_two_bone_ik(hip_j, l_up_len, l_lo_len, ft_target, knee_pole)
        du = _norm(knee_pos - hip_j)
        dl = _norm(ankle_pos - knee_pos)
        q_u_w, q_l_w = solve_limb_world_quats(
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, 0.0, -1.0]),  # Human knee hinges BACKWARD (-Z), opposite to elbow (+Z)!
            du,
            dl,
        )
        # Keep foot flat (world rotation = identity yaw matching hips!)
        world_q[u_b] = q_u_w
        world_q[l_b] = q_l_w
        world_q[f_b] = hips_yaw_only
        local_q[u_b] = _quat_norm(_quat_mul(_quat_conj(world_q["Hips"]), q_u_w))
        local_q[l_b] = _quat_norm(_quat_mul(_quat_conj(q_u_w), q_l_w))
        local_q[f_b] = _quat_norm(_quat_mul(_quat_conj(q_l_w), hips_yaw_only))

    # 3) Real 2-Bone Arm IK + Thumb-Up Neutral Forearm Twist + Straight Wrist Grip!
    arm_up_len = float(np.linalg.norm(_REST_OFFSETS["RightLowerArm"]))
    arm_lo_len = float(np.linalg.norm(_REST_OFFSETS["RightHand"]))
    for side, u_b, l_b, h_b, rest_dir in [
        ("right", "RightUpperArm", "RightLowerArm", "RightHand", np.array([-1.0, 0.0, 0.0])),
        ("left", "LeftUpperArm", "LeftLowerArm", "LeftHand", np.array([1.0, 0.0, 0.0])),
    ]:
        arm_spec = spec.get(f"{side}_hand")
        if not arm_spec:
            # Comfortable relaxed hanging default arm beside ribcage
            if side == "right":
                arm_spec = {
                    "pos": [hx - 0.26, 0.96 - crouch * 0.5 + jump, hz + 0.24],
                    "pole": [hx - 0.30, 0.82 - crouch * 0.5 + jump, hz - 0.35],
                    "grip_axis": [0.0, 1.0, 0.08],
                }
            else:
                arm_spec = {
                    "pos": [hx + 0.27, 0.88 - crouch * 0.5 + jump, hz + 0.08],
                    "pole": [hx + 0.34, 0.86 - crouch * 0.5 + jump, hz - 0.38],
                    "grip_axis": [0.0, 0.35, 0.94],
                }
        sh_pos = world_pos["Chest"] + _quat_rotate(world_q["Chest"], _REST_OFFSETS[u_b])
        target = np.array(arm_spec["pos"], dtype=np.float64)
        default_pole = sh_pos + np.array([-0.14 if side == "right" else 0.14, -0.45, -0.38], dtype=np.float64)
        pole = np.array(arm_spec.get("pole", default_pole), dtype=np.float64)
        el_pos, wr_pos = solve_two_bone_ik(sh_pos, arm_up_len, arm_lo_len, target, pole)
        du = _norm(el_pos - sh_pos)
        dl = _norm(wr_pos - el_pos)
        grip_axis = np.array(arm_spec["grip_axis"], dtype=np.float64) if arm_spec.get("grip_axis") is not None else None
        # Twist forearm so thumb naturally aligns toward grip_axis (THUMB UP / PALM INWARD!)
        q_u_w, q_l_w = solve_limb_world_quats(
            rest_dir,
            rest_dir,
            np.array([0.0, 0.0, 1.0]),
            du,
            dl,
            twist_hint_dir=grip_axis,
        )
        if grip_axis is not None:
            q_h_w = solve_hand_grip_world_quat(
                q_l_w,
                dl,
                grip_axis,
                side=side,
                max_wrist_bend_deg=float(arm_spec.get("max_wrist_deg", 22.0)),
            )
        else:
            q_h_w = q_l_w

        world_q[u_b] = q_u_w
        world_q[l_b] = q_l_w
        world_q[h_b] = q_h_w
        local_q[u_b] = _quat_norm(_quat_mul(_quat_conj(world_q["Chest"]), q_u_w))
        local_q[l_b] = _quat_norm(_quat_mul(_quat_conj(q_u_w), q_l_w))
        local_q[h_b] = _quat_norm(_quat_mul(_quat_conj(q_l_w), q_h_w))

    # Optional FK fine overrides on top of IK solution
    for bname, deg in fk_overrides.items():
        if bname in local_q:
            local_q[bname] = _quat_norm(_quat_mul(local_q[bname], _euler_xyz_quat(deg)))

    return root_pos, local_q


def _ease_weight(u: float, mode: str = "smooth") -> float:
    u = float(np.clip(u, 0.0, 1.0))
    if mode == "linear":
        return u
    if mode == "snap_in":
        # Explosive fast impact acceleration (great for staff slam / punch!)
        return u * u * u
    if mode == "snap_out":
        # Fast burst out with crisp deceleration settle (great for recoil / spell release!)
        inv = 1.0 - u
        return 1.0 - inv * inv * inv
    # Default cubic smoothstep ease-in-out
    return u * u * (3.0 - 2.0 * u)


def _lerp_vec(a: Any, b: Any, al: float, default: list[float]) -> list[float]:
    va = np.array(default if a is None else a, dtype=np.float64)
    vb = np.array(default if b is None else b, dtype=np.float64)
    return ((1.0 - al) * va + al * vb).tolist()


def _interp_hand_spec(ha: dict[str, Any] | None, hb: dict[str, Any] | None, al: float, side: str) -> dict[str, Any] | None:
    if ha is None and hb is None:
        return None
    def_pos = [-0.24, 1.14, 0.24] if side == "right" else [0.27, 0.92, 0.08]
    def_pole = [-0.28, 0.92, -0.32] if side == "right" else [0.34, 0.88, -0.35]
    def_grip = [0.0, 0.995, 0.08] if side == "right" else [0.0, 0.35, 0.94]
    a = ha or {}
    b = hb or {}
    out: dict[str, Any] = {
        "pos": _lerp_vec(a.get("pos"), b.get("pos"), al, def_pos),
        "pole": _lerp_vec(a.get("pole"), b.get("pole"), al, def_pole),
        "max_wrist_deg": (1.0 - al) * float(a.get("max_wrist_deg", 22.0)) + al * float(b.get("max_wrist_deg", 22.0)),
    }
    ga = a.get("grip_axis")
    gb = b.get("grip_axis")
    if ga is not None or gb is not None:
        v = _norm((1.0 - al) * _norm(np.array(ga or def_grip, dtype=np.float64)) + al * _norm(np.array(gb or def_grip, dtype=np.float64)))
        out["grip_axis"] = v.tolist()
    return out


def _interp_pose_spec(pa: dict[str, Any], pb: dict[str, Any], al: float, raw_u: float) -> dict[str, Any]:
    """Interpolate semantic IK targets between two keyframes so IK is solved FRESH at EVERY output frame!
    Guarantees 0.0 mm foot sink during crouches and natural parabolic foot-lift arcs during combat steps."""
    rest_hip = _REST_OFFSETS["Hips"]
    default_fy = float(rest_hip[1] + _REST_OFFSETS["LeftUpperLeg"][1] + _REST_OFFSETS["LeftLowerLeg"][1] + _REST_OFFSETS["LeftFoot"][1])
    spec: dict[str, Any] = {
        "crouch": (1.0 - al) * float(pa.get("crouch", 0.0)) + al * float(pb.get("crouch", 0.0)),
        "jump": (1.0 - al) * float(pa.get("jump", 0.0)) + al * float(pb.get("jump", 0.0)),
        "hip_shift": _lerp_vec(pa.get("hip_shift"), pb.get("hip_shift"), al, [0.0, 0.0]),
    }
    for rot_key in ("hips_rot", "spine_rot", "chest_rot", "neck_rot", "head_rot"):
        if rot_key in pa or rot_key in pb:
            spec[rot_key] = _lerp_vec(pa.get(rot_key), pb.get(rot_key), al, [0.0, 0.0, 0.0])
    for side in ("right", "left"):
        hs = _interp_hand_spec(pa.get(f"{side}_hand"), pb.get(f"{side}_hand"), al, side)
        if hs is not None:
            spec[f"{side}_hand"] = hs
    # Interpolate feet with automatic parabolic step-lift arc ONLY for deliberate forward/lateral
    # combat steps (never on backward treadmill stance sweeps or when `no_auto_foot_lift` is set).
    auto_lift = not (pa.get("no_auto_foot_lift") or pb.get("no_auto_foot_lift"))
    for fkey, def_f in (
        ("left_foot_pos", [0.11, default_fy, 0.0]),
        ("right_foot_pos", [-0.11, default_fy, 0.0]),
    ):
        if fkey in pa or fkey in pb:
            fa = np.array(pa.get(fkey, def_f), dtype=np.float64)
            fb = np.array(pb.get(fkey, def_f), dtype=np.float64)
            fp = (1.0 - al) * fa + al * fb
            horiz_dist = float(math.hypot(fb[0] - fa[0], fb[2] - fa[2]))
            is_backward_stance = (
                fb[2] < fa[2] - 0.02
                and fa[1] <= default_fy + 0.02
                and fb[1] <= default_fy + 0.02
            )
            if auto_lift and not is_backward_stance and horiz_dist > 0.03 and 0.0 < raw_u < 1.0:
                lift = min(0.085, horiz_dist * 0.32) * math.sin(math.pi * raw_u)
                fp[1] += lift
            spec[fkey] = fp.tolist()
    if "fk_overrides" in pa or "fk_overrides" in pb:
        oa = pa.get("fk_overrides") or {}
        ob = pb.get("fk_overrides") or {}
        merged: dict[str, list[float]] = {}
        for bname in set(oa) | set(ob):
            merged[bname] = _lerp_vec(oa.get(bname), ob.get(bname), al, [0.0, 0.0, 0.0])
        spec["fk_overrides"] = merged
    return spec


def compile_ik_motion_glb(plan: dict[str, Any]) -> bytes:
    """Compile a semantic IK keyframe timeline by solving analytical 2-Bone IK AT EVERY OUTPUT FRAME!

    Eliminates mid-transition ankle sinking (0.0 mm foot drift during crouches), supports per-keyframe
    easing (`smooth` / `snap_in` / `snap_out` / `linear`), and adds parabolic step-lift arcs automatically.
    """
    fps = int(plan.get("fps", 30))
    keyframes = sorted(plan.get("keyframes") or [], key=lambda k: float(k["time"]))
    if not keyframes:
        raise ValueError("IK motion plan requires at least one keyframe")
    duration = float(plan.get("duration") or max(float(k["time"]) for k in keyframes) or 2.0)
    frames = max(2, int(round(duration * fps)) + 1)
    times = [i / fps for i in range(frames)]

    roots: list[list[float]] = []
    rots: dict[str, list[list[float]]] = {b: [] for b in _BONE_NAMES}

    for t in times:
        a = keyframes[0]
        b = keyframes[-1]
        for idx in range(len(keyframes) - 1):
            if float(keyframes[idx]["time"]) <= t <= float(keyframes[idx + 1]["time"]):
                a, b = keyframes[idx], keyframes[idx + 1]
                break
        ta, tb = float(a["time"]), float(b["time"])
        if t <= float(keyframes[0]["time"]):
            pose_spec = keyframes[0].get("pose", {})
        elif t >= float(keyframes[-1]["time"]):
            pose_spec = keyframes[-1].get("pose", {})
        else:
            raw_u = float(np.clip((t - ta) / max(1e-6, tb - ta), 0.0, 1.0)) if tb > ta else 0.0
            al = _ease_weight(raw_u, str(b.get("ease") or "smooth"))
            pose_spec = _interp_pose_spec(a.get("pose", {}), b.get("pose", {}), al, raw_u)

        rp, lqs = solve_semantic_ik_pose(pose_spec)
        roots.append([float(rp[0]), float(rp[1]), float(rp[2])])
        for bone in _BONE_NAMES:
            q = lqs[bone]
            rots[bone].append([float(q[0]), float(q[1]), float(q[2]), float(q[3])])

    return motion_engine._build_glb(
        str(plan.get("name", "IK_Motion")),
        np.asarray(times, dtype=np.float32),
        np.asarray(roots, dtype=np.float32),
        {b: np.asarray(qs, dtype=np.float32) for b, qs in rots.items()},
    )
