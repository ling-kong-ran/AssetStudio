"""Optional, model-authored whole-body intervals of one motion. No per-limb motion is solved or spliced."""

from __future__ import annotations

import numpy as np

from .. import formats
from ..workflow import dependencies
from . import schema
from .rig import frame_index, inv, mix, mul, unit

ID = formats.text(None, "unique identifier of this whole-body interval")
GOAL = formats.text(None, "movement requested in this interval")
SECTIONS = formats.rows({
    "id": ID, "goal": GOAL,
    "from": formats.number(0, schema.longest, "shared beginning", "s"),
    "to": formats.number(0, schema.longest, "shared end", "s"),
    "needs": formats.ref("needs", "array of other section ids, [] for none", "only these sections' keys are inputs"),
}, None, "whole-body work on the same clock")
RETOUCH = formats.rows({"id": ID, "goal": GOAL}, None, "sections to be revised")
TRACKS = tuple(name for name in schema.TIMED if name != "path") + tuple(schema.FEET)


def _spec(revising):
    if not revising:
        return SECTIONS
    reference = formats.flag("true sends this section its previous keys as reference only. Requires the same id, from and to in currentSections",
                             optional=True)
    return {**SECTIONS, "fields": {**SECTIONS["fields"], "referencePrevious": reference}}


def explain(revising):
    return (
        "You may return one design, or add sections to your answer. With sections, design is the valid shared score on the full "
        "timeline: path, clip use, jumps, foot contacts, reference frames, shared poses and keys for the transitions. Its keys "
        "are preserved. Each section gets an independent session for whole-body keys strictly inside its interval in seconds. "
        "It sees the shared score, boundary poses and velocities, the user's locks and the keys of its declared dependencies. "
        f"It can add {', '.join(TRACKS)} keys (only air for feet). Section interiors cannot overlap because each controls the "
        "whole body. They need not cover the timeline. Dependencies must be acyclic. All keys are solved together.\n"
        "sections: " + formats.words(_spec(revising), 0)
        + ("\ncurrentDesign includes all the keys. currentSections gives the jobs. sectionTimes lists the key times in seconds by "
           "section id and track. Other keys are shared. "
           "To change only sections answer with just retouch: " + formats.words(RETOUCH, 0)
           + ". All their dependents also run again. Other sections retain their keys. "
           "To edit shared fields answer with changes, optionally together with retouch. A list replaces only that shared track, "
           "excluding section-owned keys. null deletes an optional shared field. Unmentioned shared fields stay intact. "
           "The entire motion is solved and reviewed again. A fresh design replaces the whole plan."
           if revising else "")
    )


def needs(jobs):
    return {part["id"]: part["needs"] for part in jobs}


def _list(value, spec, path, ctx):
    if not isinstance(value, list):
        formats.fail(path, "需要依赖的动作段编号列表，没有依赖时用 []")


def problems(value, seconds, *, before=None, current=None):
    """Check all ids and intervals before creating any child work."""
    field, spec = ("sections", _spec(bool(current))) if before is None else ("retouch", RETOUCH)
    wrong = []
    with formats.noting(wrong):
        formats.check(value, spec, field, {"refs": {"needs": _list}, "null": False, "found": wrong})
    if wrong:
        return wrong
    ids = set()
    for index, row in enumerate(value):
        if row["id"] in ids:
            wrong.append(formats.SpecError(f"{field}[{index}].id", "动作段编号重复"))
        ids.add(row["id"])
    if before is not None:
        for name in ids - needs(before).keys():
            wrong.append(formats.SpecError(field, f"没有动作段 {name}，当前有 {', '.join(needs(before))}"))
        return wrong
    last = 0.0
    ranges = {part["id"]: (part["from"], part["to"]) for part in current or []}
    for i, row in sorted(enumerate(value), key=lambda item: item[1]["from"]):
        if not last <= row["from"] < row["to"] <= seconds:
            wrong.append(formats.SpecError(f"sections[{i}]", f"区间须在 0 至 {seconds:g} 秒内、起点早于终点，两个区间的内部不能重叠"))
        last = max(last, row["to"])
        if row.get("referencePrevious") and ranges.get(row["id"]) != (row["from"], row["to"]):
            wrong.append(formats.SpecError(f"sections[{i}].referencePrevious", "要参考上一版关键帧，段编号和起止时间须与 currentSections 里的同一段一致"))
    if not wrong:
        try:
            dependencies.validate(needs(value))
        except ValueError as exc:
            wrong.append(formats.SpecError(field, str(exc)))
    return wrong


def fresh(shared, jobs, prior):
    """A new plan never inserts old keys. Only explicitly requested references enter a new session."""
    previous = {job["id"]: prior["done"][job["id"]] for job in jobs if job.get("referencePrevious")}
    tasks = [{name: value for name, value in job.items() if name != "referencePrevious"} for job in jobs]
    return {"shared": shared, "jobs": tasks, "done": {}, "previous": previous}


def revise(plan, retouch, *, shared=None):
    """Only jobs explicitly selected by the model and their transitive dependents are invalidated."""
    requested = {row["id"]: row["goal"] for row in retouch}
    lost = dependencies.affected(needs(plan["jobs"]), requested)
    return {"shared": plan["shared"] if shared is None else shared,
            "jobs": [{**part, "goal": requested[part["id"]]} if part["id"] in requested else part for part in plan["jobs"]],
            "done": {key: value for key, value in plan["done"].items() if key not in lost},
            "previous": {key: value for key, value in plan["done"].items() if key in lost}}


def merge(shared, additions):
    """Only insert inside a section. Existing keys, contacts and trajectory are never overwritten."""
    result = dict(shared)
    for keys in additions:
        for name, rows in keys.items():
            result[name] = sorted([*result.get(name, []), *rows], key=schema._start if name in schema.FEET else lambda row: row["t"])
    return result


def ownership(plan):
    """The parent already has the complete design. Only identify which keys each section can replace."""
    return {job: {name: [row["t"] for row in rows] for name, rows in tracks.items()} for job, tracks in plan["done"].items()}


def checked(raw, job, shared, known, inputs):
    if not isinstance(raw, dict) or set(raw) != {"keys"} or not isinstance(raw["keys"], dict):
        return None, [formats.SpecError("answer", "需要 keys 对象")]
    keys = raw["keys"]
    if set(keys) - set(TRACKS):
        return None, [formats.SpecError("keys", f"可以加入的轨道有 {', '.join(TRACKS)}")]
    wrong = schema.problems({**{key: shared[key] for key in ("seconds", "loop", "beats")}, **keys})
    if wrong:
        return None, wrong
    for name, rows in keys.items():
        for i, row in enumerate(rows):
            if name in schema.FEET and row["type"] != "air":
                wrong.append(formats.SpecError(f"keys.{name}[{i}]", "支撑和自由区间由共享设计规定，这里只能加入 air"))
            elif not job["from"] < row["t"] < job["to"]:
                wrong.append(formats.SpecError(f"keys.{name}[{i}].t", f"必须在 {job['from']:g} 和 {job['to']:g} 秒之间，不含边界"))
    if not wrong:
        wrong = schema.problems(merge(shared, [*inputs.values(), keys]), known)
    return keys, wrong


def anchors(jobs, solved):
    """Pose and velocity at each boundary on the common solve. World positions include travel for in-place delivery."""
    names = ("Hips", "Spine2", "Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot")
    places = solved.motion.places(names)
    times, last = solved.times, len(solved.times) - 1
    snapshots = {}
    for t in {part[edge] for part in jobs for edge in ("from", "to")}:
        # A section can meet the next one between samples. The frame number is for the playhead;
        # the pose is at the actual instant, with a central difference on an exact sample.
        sample = np.clip(t, times[0], times[-1])
        a = max(0, int(np.searchsorted(times, sample, side="left")) - 1)
        b = min(last, int(np.searchsorted(times, sample, side="right")))
        dt = times[b] - times[a]
        i = max(0, b - 1)
        fraction = (sample - times[i]) / (times[b] - times[i])
        pose = {}
        for name, track in places.items():
            at = (1 - fraction) * (track[i] + solved.shift[i]) + fraction * (track[b] + solved.shift[b])
            velocity = (track[b] + solved.shift[b] - track[a] - solved.shift[a]) / dt
            turns = solved.motion.turn(name)
            orientation = mix(turns[i], turns[b], fraction)
            delta = mul(turns[b], inv(turns[a]))
            if delta[3] < 0:
                delta = -delta
            spin = unit(delta[:3]) * np.degrees(2 * np.arctan2(np.linalg.norm(delta[:3]), delta[3])) / dt
            pose[name] = {"meters": np.round(at, 5).tolist(), "metersPerSecond": np.round(velocity, 5).tolist(),
                          "rotation": np.round(orientation, 5).tolist(), "degreesPerSecond": np.round(spin, 3).tolist()}
        snapshots[t] = {"frame": min(last, frame_index(t)), "joints": pose}
    return {job["id"]: {edge: snapshots[job[edge]] for edge in ("from", "to")} for job in jobs}
