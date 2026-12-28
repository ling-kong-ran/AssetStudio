"""What a person marked in a motion: joints, a stretch of time, or both. A change takes only that from the new motion;
everything else stays in the file as it was."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from .. import const, motion_doc, motion_edit, motion_library
from ..motion_doc import MotionDocumentModel, PoseKeyOverride
from ..i18n import tr
from ..store import Problem
from . import clips as library
from . import measure
from .rig import FPS, STANDARD, angle, library_indices, mix, read_clip, write_clip
from .schema import longest

SLOTS = tuple(motion_edit.SKELETON_STANDARD_MAPS[STANDARD])
BLEND = 0.15  # seconds at most, at each end of a marked stretch, that lead from the old motion into the new one
SHORTEST = 3 / FPS  # seconds: in fewer frames the ways in and out leave nothing of the new motion
_LEGS = {side: tuple(f"{side}_{part}" for part in ("upper_leg", "lower_leg", "foot", "toes")) for side in ("left", "right")}
_ARMS = {side: (*(f"{side}_{part}" for part in ("shoulder", "upper_arm", "lower_arm", "hand")), *motion_library._FINGER_SLOTS[side])
         for side in ("left", "right")}
# What has to move with a joint for it to get somewhere. Every other joint stands for itself.
COVERS = {"hips": ("hips", *_LEGS["left"], *_LEGS["right"]), "chest": ("spine", "chest", "upper_chest"), "head": ("neck", "head"),
          **{f"{side}_hand": arm for side, arm in _ARMS.items()}, **{f"{side}_foot": leg for side, leg in _LEGS.items()}}
Mark = dict[str, Any]  # {"joints": [slot] or None, "span": {"from", "to"} or None, "seconds": the length of the motion}


def _bad(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def _slots(joints: list[str]) -> list[str]:
    return list(dict.fromkeys(slot for joint in joints for slot in COVERS.get(joint, (joint,))))


def marked(store: Any, ident: str, joints: Any, span: Any) -> Mark | None:
    """The checked mark in the motion `ident`; None when nothing is marked."""
    if joints is None and span is None:
        return None
    if joints is not None and (not isinstance(joints, list) or not joints or not all(joint in SLOTS for joint in joints)):
        raise _bad(tr("选中的关节无效，可以是：{names}", names=", ".join(SLOTS)))
    clip = motion_edit._SampledClip(motion_edit._load_glb(store.read_asset_bytes(ident, purpose="internal")), 0, FPS, store=store, asset_id=ident)
    if clip.duration > longest():
        raise _bad(tr("这段动作长 {seconds} 秒，超过 {most} 秒的动作不能只改其中一部分。请先剪短，或在「设置 → 运行限制」里把「{limit}」改大",
                      seconds=f"{clip.duration:g}", most=f"{longest():g}", limit=const.shown("size.motion")))
    if missing := [joint for joint in joints or () if joint not in clip.rig]:
        raise _bad(tr("这段动作的骨架里没有这些关节：{names}", names=", ".join(missing)))
    if span is not None:
        given = isinstance(span, dict) and set(span) == {"from", "to"} and all(
            isinstance(at, (int, float)) and not isinstance(at, bool) for at in span.values())
        if not given or span["from"] < -1e-6 or span["to"] - span["from"] < SHORTEST - 1e-6 or span["to"] > clip.duration + 1 / FPS:
            raise _bad(tr("选中的时间段无效：需要 from 和 to，在 0 到 {seconds} 秒之间，至少相隔 {least} 秒",
                          seconds=f"{clip.duration:.2f}", least=f"{SHORTEST:g}"))
        span = {"from": max(0.0, float(span["from"])), "to": min(clip.duration, float(span["to"]))}
    return {"joints": list(dict.fromkeys(joints)) if joints else None, "span": span, "seconds": round(clip.duration, 3)}


def named(mark: Mark) -> str:
    """What is marked, in the words a model reads."""
    return " in ".join(filter(None, [f"the joints {', '.join(_slots(mark['joints']))}" if mark["joints"] else "",
                                     f"the time from {mark['span']['from']:.2f} s to {mark['span']['to']:.2f} s" if mark["span"] else ""]))


def said(mark: Mark) -> str:
    """For the instructions of a change with a mark."""
    return (f"The person marked {named(mark)}. Only that is taken from your design; every other joint and moment is put back to the motion as it "
            f"was, so whatever you change there has no effect. Keep `seconds` at {mark['seconds']:g}. If what is asked for cannot be done like this, add "
            '"outside" to the answer: one sentence, in the language of the request, that says what else has to change and why. Then the whole design is taken.')


# ---------------------------------------------------------------- putting it together
def _weights(times: np.ndarray, span: dict[str, float] | None, loop: bool) -> np.ndarray:
    """How much of the new motion there is at each time: nothing outside the stretch, all of it inside, a short way between."""
    if span is None:
        return np.ones(len(times))
    begin, end, last = span["from"], span["to"], float(times[-1])
    way = min(BLEND, (end - begin) / 4)
    whole = begin <= 1e-6 and end >= last - 1e-6
    # An end of the motion has nothing beside it that it would have to meet, unless it runs on into its beginning.
    into = np.ones(len(times)) if begin <= 1e-6 and (whole or not loop) else np.clip((times - begin) / way, 0, 1)
    out = np.ones(len(times)) if end >= last - 1e-6 and (whole or not loop) else np.clip((end - times) / way, 0, 1)
    weight = np.minimum(into, out)
    return weight * weight * (3 - 2 * weight)


def held(mark: Mark, keyed: MotionDocumentModel) -> list[PoseKeyOverride]:
    """The poses set by hand on what is marked."""
    joints, span = _slots(mark["joints"]) if mark["joints"] else None, mark["span"]
    return [key for key in keyed.overrides if (joints is None or key.bone in joints)
            and (span is None or span["from"] <= key.frame / keyed.fps <= span["to"])]


def _beside_keys(clip: motion_edit._SampledClip, keyed: MotionDocumentModel | None, loop: bool) -> dict[tuple[int, str], np.ndarray]:
    """How much may change beside the poses set by hand: nothing at such a pose. What a key adds to the motion then stays the
    same as far as it reaches, also outside the stretch."""
    out: dict[tuple[int, str], np.ndarray] = {}
    names, last = {node.get("name"): i for i, node in enumerate(clip.nodes)}, float(clip.times[-1])
    for key in keyed.overrides if keyed else ():
        node, away = clip.rig.get(key.bone, names.get(key.bone)), np.abs(clip.times - key.frame / keyed.fps)
        free = np.clip((np.minimum(away, last - away) if loop else away) / BLEND, 0, 1)
        for path in ("translation", "rotation"):
            if node is not None and getattr(key, path) is not None:
                out[node, path] = out.get((node, path), 1.0) * free * free * (3 - 2 * free)
    return out


def merged(base: bytes, changed: bytes, mark: Mark, *, loop: bool, keyed: MotionDocumentModel | None = None, **rig: Any) -> bytes:
    """`base` with what is marked taken from `changed`, a motion on the same skeleton. `keyed`: the poses set by hand that are laid
    on `base` afterwards. `rig` says how the joints of `base` are called, as for `_SampledClip`."""
    before = motion_edit._SampledClip(motion_edit._load_glb(base), 0, FPS, **rig)
    after = motion_edit._SampledClip(motion_edit._load_glb(changed), 0, FPS, allow_empty=True)
    if abs(before.duration - after.duration) > 1.5 / FPS:
        raise ValueError(f"the changed motion is {after.duration:.3f} s long, the marked one {before.duration:.3f} s")
    if motion_edit.rig_structure(before.doc.gltf) == motion_edit.rig_structure(after.doc.gltf):
        index = {i: i for i in range(len(before.nodes))}
    elif rig.get("skeleton_standard") == STANDARD:
        # Shipped and authored library clips can order the same standard's joints differently.
        incoming = library_indices(after.nodes)
        index = {i: incoming[joint] for joint, i in library_indices(before.nodes).items()}
    else:
        raise ValueError(tr("局部修改前后角色骨架不一致，请在当前版本上重新选择关节"))
    after.times = np.minimum(before.times, after.duration)
    whole, beside = _weights(before.times, mark["span"], loop), _beside_keys(before, keyed, loop)
    if mark["joints"]:
        nodes = [before.rig[slot] for slot in _slots(mark["joints"]) if slot in before.rig]
    else:
        animated = {node for node, _ in after.channels}
        nodes = sorted({node for node, _ in before.channels} | {node for node, other in index.items() if other in animated})
    for node in nodes:
        there = index.get(node)
        if there is None:
            raise ValueError(f"the changed motion has no joint {before.nodes[node].get('name')!r}")
        for path in ("translation", "rotation", "scale"):
            old, new = before.track(node, path), after.track(there, path)
            if (node, path) not in before.channels and (there, path) not in after.channels:
                continue
            weight = whole * beside.get((node, path), 1.0)
            before.set_track(node, path, mix(old, new, weight) if path == "rotation" else old + (new - old) * weight[:, None])
    ground = motion_doc.ground_at(before.anim, before.times)
    incoming = motion_doc.ground_at(after.anim, after.times)
    for i, side in enumerate(("left", "right")):
        if before.rig.get(side + "_foot") in nodes:
            ground[:, i] += whole * (incoming[:, i] - ground[:, i])
    motion_doc.write_ground(before.anim, before.times, ground)
    return before.bake()


def _same_body(store: Any, motion: str, model: str) -> bool:
    """A shared skeleton never identifies the target surface; only explicit provenance does."""
    if motion == model:
        return True
    origin, edited = store.operation(motion), store.operation(model)
    return ((isinstance(origin, dict) and origin.get("modelId") == model)
            or (isinstance(edited, dict) and edited.get("baseAssetId") == motion))


def _base(store: Any, ident: str, model_id: str | None) -> tuple[bytes, dict[str, Any]]:
    """The marked motion on the skeleton of the result, and how its joints are called there."""
    if model_id is None:
        return library.on_skeleton(store, ident), {"skeleton_standard": STANDARD}
    data = store.read_asset_bytes(ident, purpose="internal")
    if _same_body(store, ident, model_id):
        return data, {"store": store, "asset_id": ident}
    with store.open_asset_path(model_id) as path:
        return (motion_edit.retarget_motion(data, path, store=store, source_asset_id=ident, target_asset_id=model_id),
                {"store": store, "asset_id": model_id})


def applied(store: Any, ident: str, changed: bytes, mark: Mark, *, loop: bool, model_id: str | None = None,
            keyed: MotionDocumentModel | None = None) -> bytes:
    """The motion `ident` with what is marked in it taken from `changed`, on the skeleton of `model_id` or the library's."""
    base, rig = _base(store, ident, model_id)
    return merged(base, changed, mark, loop=loop, keyed=keyed, **rig)


def seen(store: Any, ident: str, design: dict[str, Any], solved: Any, mark: Mark, *,
         keyed: MotionDocumentModel | None = None) -> tuple[Any, list[measure.Finding]]:
    """The solved design as it comes out under the mark, and what is wrong with it that was not before."""
    base, rig = _base(store, ident, None)
    motion = read_clip(merged(base, write_clip(solved.motion, "motion"), mark, loop=design["loop"], keyed=keyed, **rig))
    known = {str(one) for one in measure.body(read_clip(base))}
    solved = dataclasses.replace(solved, motion=motion)
    return solved, [one for one in measure.findings(design, solved) if str(one) not in known]


def strayed(store: Any, ident: str, changed: str, mark: Mark) -> list[str]:
    """What differs outside the mark between the motion `ident` and its version `changed`, which was not made by `applied`."""
    before, after = (motion_edit._SampledClip(motion_edit._load_glb(store.read_asset_bytes(one, purpose="internal")), 0, FPS, store=store, asset_id=one)
                     for one in (ident, changed))
    if abs(before.duration - after.duration) > 1.5 / FPS:
        return [tr("长度（{before} 秒变成 {after} 秒）", before=f"{before.duration:.2f}", after=f"{after.duration:.2f}")]
    after.times = np.minimum(before.times, after.duration)
    beside = _weights(before.times, mark["span"], False) == 0
    covered = set(_slots(mark["joints"])) if mark["joints"] else set(before.rig)
    shared = [slot for slot in before.rig if slot in after.rig]
    out = [slot for slot in before.rig if slot not in after.rig]
    for slot in shared:
        frames = beside if slot in covered else np.ones(len(before.times), bool)
        turns = angle(before.track(before.rig[slot], "rotation"), after.track(after.rig[slot], "rotation"))
        if frames.any() and turns[frames].max() > 1.0:
            out.append(slot)
    return out
