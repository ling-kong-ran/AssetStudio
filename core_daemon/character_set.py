"""What each clip of a character is for, and what an engine needs to know to switch between them.

The use of a clip is chosen by the user or the agent (`role`); it is never read from a name. A clip with a role is made fit
for a character that game code moves, and what the code needs (speed over ground, take-off) is measured and written into the
GLB next to the clip. The engine deliveries build their state machines from that."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import motion_edit
from .i18n import tr
from .store import Problem

LOOPING = ("idle", "walk", "run")
ONCE = ("jump", "attack", "hit", "death")
#: `action` is any other one-off move; there may be several, each with a name of its own.
ROLES = (*LOOPING, *ONCE, "action")
LOCOMOTION = "locomotion"  # the state that blends idle, walk and run by speed

STATE_KEY = "assetstudio_state"
_CLIP_KEYS = {"assetId", "presetId", "name", "role", "speed", "leftHandPose", "rightHandPose"}
# Godot's state machine has its own Start and End, Unity's has the parameter `speed`.
_TAKEN = {*ROLES, LOCOMOTION, "start", "end", "speed"}
_MIN_AIRTIME = 0.1      # s
# Lengths, and lengths per second, as a share of the hips' height: characters come in all sizes.
_PLANTED = 0.027        # a foot this close to its lowest point carries the weight
_MIN_SPEED = 0.1        # feet that move less than this do not walk
_AIRBORNE = 0.045       # between the lower foot and the floor
# A limb the rig map leaves out would stay stiff in the engine.
_BODY = ["hips", *(f"{side}_{part}" for side in ("left", "right") for part in ("upper_arm", "lower_arm", "upper_leg", "lower_leg", "foot"))]
_DRIFT = 0.25           # a one-off move that travels further than this leaves its collision shape


def _action_name(name: Any, index: int) -> str:
    text = str(name or "").strip()
    if not text:
        raise Problem(422, tr("第 {index} 段动作的用途是“其他动作”，请给它起一个名字，引擎里用这个名字触发它", index=index + 1),
                      code="INVALID_CLIP_SPEC", extra={"index": index})
    if text.casefold() in _TAKEN:
        raise Problem(422, tr("第 {index} 段动作的名字 {name} 已被状态机占用，请换一个", index=index + 1, name=text),
                      code="INVALID_CLIP_SPEC", extra={"index": index})
    # What Blender, Godot and Unity all keep as it is.
    if len(text.encode("utf-8")) > 60 or not all(c.isalnum() or c in " _-" for c in text):
        raise Problem(422, tr("第 {index} 段动作的名字 {name} 不能用：只能有文字、数字、空格、下划线和短横，最多 20 个汉字或 60 个字母", index=index + 1, name=text),
                      code="INVALID_CLIP_SPEC", extra={"index": index})
    return text


def check_clips(clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The clips with the names they get in the file. Clips with a role come first, idle before the others.

    Clips without a role are packed under their own name and take no part in the state machine."""
    checked, seen = [], set()
    for index, spec in enumerate(clips):
        def refuse(message: str) -> Problem:
            return Problem(422, message, code="INVALID_CLIP_SPEC", extra={"index": index})

        if not isinstance(spec, dict) or set(spec) - _CLIP_KEYS:
            extra = ", ".join(sorted(set(spec) - _CLIP_KEYS)) if isinstance(spec, dict) else str(spec)
            raise refuse(tr("第 {index} 段动作有不认识的字段 {names}，可用的字段：{allowed}", index=index + 1, names=extra, allowed=", ".join(sorted(_CLIP_KEYS))))
        if bool(spec.get("assetId")) == bool(spec.get("presetId")):
            raise refuse(tr("第 {index} 个动作片段必须提供 presetId 或 assetId", index=index + 1))
        role, speed = spec.get("role"), spec.get("speed")
        if role is not None and role not in ROLES:
            raise refuse(tr("第 {index} 段动作的用途 {role} 无效，可选：{allowed}", index=index + 1, role=role, allowed=", ".join(ROLES)))
        if speed is not None and (role not in ("walk", "run") or isinstance(speed, bool) or not isinstance(speed, (int, float))
                                  or not math.isfinite(speed) or not 0 < speed <= 100):
            raise refuse(tr("第 {index} 段动作的速度无效：只有走和跑能指定，单位米/秒，大于 0，最多 100", index=index + 1))
        if role is None:
            name = str(spec.get("name") or "").strip()[:64]
            if not name:
                raise refuse(tr("第 {index} 段动作既没有用途也没有名字，请至少填一项", index=index + 1))
        elif role == "action":
            name = _action_name(spec.get("name"), index)
        else:
            if spec.get("name") is not None:
                raise refuse(tr("第 {index} 段动作的用途是 {role}，片段名固定为 {role}，不要再填 name", index=index + 1, role=role))
            name = role
        if name.casefold() in seen:
            raise refuse(tr("有两段动作都叫 {name}，每个名字和用途只能用一次", name=name))
        seen.add(name.casefold())
        checked.append({**spec, "name": name})
    if any(c.get("role") for c in checked) and not any(c.get("role") == "idle" for c in checked):
        raise Problem(422, tr("动作集里缺少待机动作。角色停下来时要播放它，请把一段动作的用途设为待机"), code="INVALID_CLIP_SPEC")
    order = {role: i for i, role in enumerate(ROLES)}
    return sorted(checked, key=lambda c: order.get(c.get("role"), len(ROLES)))


def _shift_hips(clip: motion_edit._SampledClip, offset: np.ndarray) -> None:
    """Move the hips by world offsets, one per frame."""
    hips = clip.rig["hips"]
    parent = clip.parents.get(hips)
    basis = clip.rest_world[parent][:3, :3] if parent is not None else np.eye(3)
    clip.set_track(hips, "translation", clip.track(hips, "translation") + offset @ np.linalg.pinv(basis).T)


def _sample(data: bytes, store, rig_id: str) -> tuple[motion_edit._SampledClip, dict[str, np.ndarray]]:
    clip = motion_edit._SampledClip(motion_edit._load_glb(data), 0, motion_edit.DEFAULT_FPS, store=store, asset_id=rig_id,
                                    required_slots=_BODY)
    return clip, motion_edit._positions(clip, clip.world())


def _feet(clip: motion_edit._SampledClip) -> list[str]:
    """What touches the floor on each side: the toes where the rig has them, else the foot."""
    return [f"{side}_toes" if f"{side}_toes" in clip.rig else f"{side}_foot" for side in ("left", "right")]


def _leg(clip: motion_edit._SampledClip) -> float:
    """Height of the hips over the feet in the rest pose."""
    return float(clip.rest_world[clip.rig["hips"]][1, 3] - min(clip.rest_world[clip.rig[k]][1, 3] for k in _feet(clip)))


def _stride(clip: motion_edit._SampledClip, positions: dict[str, np.ndarray]) -> np.ndarray:
    """Velocity over ground of a walk or run: opposite to how a planted foot moves under the hips. It holds for clips that
    travel and for clips that stay in place. Zero when no foot is ever planted."""
    steps = []
    for key in _feet(clip):
        foot = positions[key]
        planted = foot[:, 1] < foot[:, 1].min() + _PLANTED * _leg(clip)
        velocity = np.gradient(foot - positions["hips"], clip.times, axis=0)[planted]
        # The median leaves out the moments of touching down and lifting off.
        steps.append(-np.median(velocity, axis=0) * [1, 0, 1])
    return np.mean(steps, axis=0)


def _travel(positions: dict[str, np.ndarray]) -> np.ndarray:
    hips = positions["hips"]
    return (hips[-1] - hips[0]) * [1, 0, 1]


def fit_clip(data: bytes, spec: dict[str, Any], *, store, rig_id: str) -> tuple[bytes, dict[str, Any], list[str]]:
    """Make a retargeted clip fit for its role. Returns the clip, its entry for the state machine, and what the user should know.

    Looping clips stay in place, because the character is moved by the game; their own speed over ground is measured so the
    feet do not slide. A jump stays on the floor for the same reason, and says when it takes off and how long it is in the air."""
    role, name = spec["role"], spec["name"]
    clip, positions = _sample(data, store, rig_id)
    state: dict[str, Any] = {"role": role}
    warnings: list[str] = []
    travel, leg = _travel(positions), _leg(clip)
    if role in LOOPING:
        if role != "idle":
            if spec.get("speed") is not None:
                state["speed"] = float(spec["speed"])
            else:
                stride = _stride(clip, positions) if len(clip.times) > 2 else np.zeros(3)
                speed = float(np.linalg.norm(stride))
                if speed < _MIN_SPEED * leg:
                    raise Problem(422, tr("量不出“{name}”的移动速度：脚没有在地面上往后走。请换一段动作，或直接填写它的速度（米/秒）", name=name),
                                  code="CLIP_SPEED_UNKNOWN", extra={"role": role})
                state["speed"] = round(speed, 3)
                if stride[2] < 0.7 * np.linalg.norm(stride):
                    warnings.append(tr("“{name}”不是朝模型正面走的，在引擎里角色会侧着或倒着移动", name=name))
        _shift_hips(clip, -np.linspace(0, 1, len(clip.times))[:, None] * travel)
        data = clip.bake()
    elif role == "jump":
        floor = min(float(clip.rest_world[clip.rig[k]][1, 3]) for k in ("left_foot", "right_foot", "left_toes", "right_toes") if k in clip.rig)
        height = np.maximum(0, np.minimum(positions["left_foot"][:, 1], positions["right_foot"][:, 1]) - floor)
        start, stop = max(motion_edit._spans(height > _AIRBORNE * leg), key=lambda s: s[1] - s[0], default=(0, 0))
        airtime = float(clip.times[stop - 1] - clip.times[start]) if stop > start else 0.0
        if airtime >= _MIN_AIRTIME:
            state.update(takeoff=round(float(clip.times[start]), 3), airtime=round(airtime, 3))
            _shift_hips(clip, -height[:, None] * [0, 1, 0])
            data = clip.bake()
        else:
            warnings.append(tr("“{name}”里双脚没有离地，在引擎里只会播放动作，角色不会跳起来", name=name))
    if role not in LOOPING and role != "death" and np.linalg.norm(travel) > _DRIFT * leg:
        warnings.append(tr("“{name}”自己会移动 {distance} 米，播完后角色会回到原来的位置；需要的话先在动作工坊把它改成原地", name=name, distance=f"{np.linalg.norm(travel):.1f}"))
    return data, state, warnings


def check_speeds(states: list[dict[str, Any]]) -> None:
    speeds = {s["role"]: s["speed"] for s in states if "speed" in s}
    if len(speeds) == 2 and speeds["run"] <= speeds["walk"]:
        raise Problem(422, tr("跑的速度（{run} 米/秒）没有比走（{walk} 米/秒）快，引擎没法按速度切换。请换一段动作，或直接填写速度", run=speeds["run"], walk=speeds["walk"]),
                      code="CLIP_SPEED_ORDER")


def mark(animation: dict[str, Any], state: dict[str, Any]) -> None:
    animation["extras"] = {**(animation.get("extras") or {}), "loop": state["role"] in LOOPING, STATE_KEY: state}


def read_states(glb: bytes) -> list[dict[str, Any]]:
    """The clips of a GLB that have a role: name, role, loop, duration in seconds, and what was measured. Empty for other models."""
    doc = motion_edit._load_glb(glb)
    found = []
    for animation in doc.gltf.get("animations") or []:
        extras = animation.get("extras")
        state = extras.get(STATE_KEY) if isinstance(extras, dict) else None
        if state is None:
            continue
        if not isinstance(state, dict) or state.get("role") not in ROLES or not animation.get("name"):
            raise Problem(422, tr("模型里“{name}”的动作用途记录无法识别，请重新合成角色动作集", name=animation.get("name") or "?"))
        found.append({"clip": animation["name"], "loop": state["role"] in LOOPING,
                      "duration": round(float(motion_edit._animation_times(doc, animation)[-1]), 4), **state})
    return found
