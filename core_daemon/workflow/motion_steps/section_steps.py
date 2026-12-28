"""A planner may delegate intervals. Child runs share only the declared inputs and return keys, never solved clips."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ... import designing
from ...i18n import tr
from ...motion_design import clips, design, make, schema, sections
from ...store import Problem
from .. import dependencies, gates
from . import screen


def targeted(state, notes, words):
    """Only explicit section selections can bypass replanning. A frame number does not choose an owner."""
    if words or not notes or any("target" not in row for row in notes):
        return None
    selected = []
    for part in state["sections"]["jobs"]:
        rows = [row for row in notes if row["target"] == part["id"]]
        if rows:
            selected.append({"id": part["id"], "goal": screen.change(rows, part["goal"])})
    return selected


def begin(ctx, state, arrangement, about, mark):
    """Measure the two sides of every boundary on the same shared body, in the original clock."""
    shared = arrangement["shared"]
    solved, _ = make.checked(shared, state.get("sources") or {}, ctx.store)
    known = {**clips.catalogue(), **(state.get("facts") or {})}
    selected = {row["clip"]: known[row["clip"]] for row in shared.get("clips") or []}
    ctx.log(tr("正在按共同的时间轴安排 {n} 段全身动作", n=len(arrangement["jobs"]) - len(arrangement["done"])))
    return {**arrangement, "anchors": sections.anchors(arrangement["jobs"], solved), "clips": selected, "about": about, "mark": mark}


def _task(state, job):
    group = state["sections"]
    key = job["id"]
    shown = state.get("preview") or state.get("given") or {}
    times = [row for row in shown.get("moments") or [] if job["from"] <= row["seconds"] <= job["to"]]
    facts = [row["what"] for kind in ("issues", "measurements") for row in shown.get(kind) or []
             if (any(job["from"] <= t <= job["to"] for t in row["joins"]) if row.get("joins") else
                 row["from"] <= job["to"] and row["to"] >= job["from"])]
    notes = [row for row in state.get("frameNotes") or [] if row.get("target") == key]
    job_data = {
        "request": state["plan"]["goal"], "about": group["about"], "lockedOutside": group["mark"],
        "section": job, "shared": group["shared"], "clips": group["clips"], "boundaries": group["anchors"][key],
        "previousKeys": (group.get("previous") or {}).get(key), "measuredProblems": facts,
        "dependencies": {name: group["done"][name] for name in job["needs"]},
    }
    return {"sectionJob": job_data, "pictures": state.get("pictures") or [], "sectionPictures": times,
            "frameNotes": notes, "sectionReview": {k: shown[k] for k in ("clip", "screenSha256", "surface")} if notes else {}}


def wait(state):
    """Give each section the keys it declared as inputs, as soon as they are available."""
    group = state["sections"]
    jobs = {part["id"]: part for part in group["jobs"]}
    done, notes = dict(group["done"]), []
    needs = sections.needs(group["jobs"])
    if not dependencies.ready(needs, done):
        raise Problem(422, tr("没有可以执行的动作段，请检查任务依赖"), code="MOTION_SECTION")

    def child(key):
        current = {**state, "sections": {**group, "done": done}}
        return {"graph": "section", "key": key, "title": jobs[key]["goal"], "input": _task(current, jobs[key]), "required": True}

    def receive(row):
        result = row["output"]
        if "keys" not in result:
            raise Problem(422, tr("动作段 {id} 没有交回关键帧", id=row["key"]), code="MOTION_SECTION")
        done[row["key"]] = result["keys"]
        notes.extend(result["plan"]["notices"])
        return True

    gates.wait_plan(needs, done, child, receive)
    if len(done) < len(jobs):
        return {"sections": {**group, "done": done}, "goto": "wait_sections", "notices": notes}
    combined = sections.merge(group["shared"], [done[key] for key in jobs])
    if wrong := schema.problems(combined, group["clips"]):
        raise Problem(422, tr("合并动作段后方案有冲突：{problem}", problem="；".join(map(str, wrong))), code="MOTION_SECTION")
    # The editable provenance contains no prompt files, references, attempts or stale child inputs.
    return {"sections": {"shared": group["shared"], "jobs": group["jobs"], "done": done}, "design": combined, "goto": "", "notices": notes}


def perform(state: dict[str, Any]):
    ctx = gates.context()
    job = state["sectionJob"]
    images = [*designing.references(state.get("pictures") or []),
              *(designing.Picture(f"CURRENT at {row['seconds']:.3f} s {row['name']}", Path(row["path"]).read_bytes(), "current")
                for row in state["sectionPictures"]),
              *screen.frames(ctx, state["sectionReview"], {row["frame"] for row in state["frameNotes"]})]

    def called(attempt):
        ctx.check_cancelled()
        ctx.log(tr("动作段有不符合格式的地方，退回模型修改（第 {n} 次）", n=attempt) if attempt else
                tr("正在设计第 {start} 至 {end} 秒的全身动作", start=job["section"]["from"], end=job["section"]["to"]))

    return {"sectionResult": design.section(ctx.store, job, pictures=images, on_call=called)}


def output(state):
    return state["sectionResult"]
