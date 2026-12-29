"""Preserve verified local drawings across explicit instance placement, including an older grounded assembly."""
from __future__ import annotations

from copy import deepcopy

from .. import checkpointer
from . import sheets


def _link(sheet, comp, source):
    return {"local": sheet.get("binding"), "placed": sheets.binding(comp, source), "sha256": sheet.get("sha256")}


def accepted(state, sheet, comp, source):
    if sheets.accepted(sheet, comp, source):
        return True
    cid = comp["id"]
    if not sheet.get("binding") or sheet.get("componentId") != cid or not sheets.verified(sheet, comp):
        return False
    link = _link(sheet, comp, source)
    return any(row.get("drawingPlacements", {}).get(cid) == link for row in state.get("history") or ())


def record(state, updates):
    """Only a successful placement operation can record a second coordinate frame for the local drawing."""
    given = state.get("sheets") or {}
    if not given or not updates:
        return {}
    source = sheets._source(state)
    links = {}
    for cid, change in updates.items():
        sheet, before = given.get(cid), state["components"].get(cid)
        if not before or not change or not sheet or sheet.get("baseline"):
            continue
        after = {**before, **change}
        if not accepted(state, sheet, before, source) or accepted(state, sheet, after, source):
            continue
        # Position, scale and a joint's world-space origin can move together. All other inputs,
        # including the local design, joint type, parent, axis and range, must still agree exactly.
        local = {**after, "placements": before["placements"]}
        if (after.get("joint") or {}).get("origin") and (before.get("joint") or {}).get("origin"):
            local["joint"] = {**after["joint"], "origin": before["joint"]["origin"]}
        if sheets.binding(local, source) == sheets.binding(before, source):
            sheets._verify_file(sheet, cid)
            links[cid] = _link(sheet, after, source)
    return {"drawingPlacements": links} if links else {}


def _previous(ctx, history, index):
    """Follow only the current branch to its immediate pre-transform state."""
    saver = checkpointer.open_saver(ctx.store)
    config = {"configurable": {"thread_id": ctx.run_id}}
    seen = set()
    while config and config["configurable"]["thread_id"] == ctx.run_id:
        ctx.check_cancelled()
        saved = saver.get_tuple(config)
        if not saved:
            break
        if saved.checkpoint["id"] in seen:
            break
        seen.add(saved.checkpoint["id"])
        state = saved.checkpoint["channel_values"]
        entries = state.get("history") or []
        if entries != history[:len(entries)]:
            break
        if len(entries) <= index:
            return state
        config = saved.parent_config
    return None


def recover_registration(ctx, state):
    """Recover an automatic image fit from before the fitter preserved registered mount planes.

    Prove the layout on the current branch is still the solver's output, and that the signed-off
    local drawings and the explicit mount identities are unchanged. Never infer an offset from a
    picture, a component name, a different run or a later placement decision.
    """
    from ... import assembly_constraints
    from . import blockout, plan

    draft = state.get("blockout") or {}
    fit = draft.get("layout") or {}
    if (not state.get("modulePlan") or state.get("reviewRound") or state.get("assembly")
            or any(c.get("fitting") for c in state["components"].values())
            or not state.get("targetLength") or state.get("planFeedback") or not draft.get("passed")
            or fit.get("selected") != "solver" or "mountPlanes" in fit or not ctx.unattended()):
        return {}
    history = state.get("history") or []
    steps = [i for i, row in enumerate(history) if row.get("node") == "blockout"]
    if (not steps or any(history[i].get("decision") for i in steps)
            or history[steps[-1]].get("passed") is not True):
        return {}
    saved = {p["id"]: p for p in history[steps[-1]].get("placements", ())}
    current = blockout.placements_of(state)
    if not current or len(current) != len(saved) or any(
            any(saved.get(p["id"], {}).get(k) != value for k, value in p.items()) for p in current):
        return {}
    before = _previous(ctx, history, steps[0])
    if (not before or before.get("order") != state["order"] or before.get("targetLength") != state["targetLength"]
            or before.get("planRound") != state.get("planRound") or sheets._source(before) != sheets._source(state)):
        return {}
    original = {key: before["components"][key] for key in before["order"]}
    planes = assembly_constraints.mounted_planes(original)
    proposed = {}
    for cid, owner in original.items():
        part = state["components"][cid]
        poses = {p["id"]: p for p in owner["placements"]}
        if (part.get("mountOn") != owner.get("mountOn") or part.get("joint") != owner.get("joint")
                or set(poses) != {p["id"] for p in part["placements"]}):
            return {}
        changed = deepcopy(part)
        for place in changed["placements"]:
            key = place["id"]
            for axis in planes.get(key, ()):
                if place.get("pivotYUp") is not None or place.get("spanSeat"):
                    return {}
                place["centerYUp"][axis] = poses[key]["centerYUp"][axis]
        if changed != part:
            proposed[cid] = changed
    if proposed:
        plan._check_bounds(list(proposed.values()), state["targetLength"])
        if sheets.pending_sheets({**state, "components": {**state["components"], **proposed}}):
            return {}
    return proposed


def recover(ctx, state):
    """Only migrate an old, recorded uniform change of coordinates. Require exact forward replay."""
    from . import contour_fit, part_views

    transform = (state.get("interfaces") or {}).get("worldTransform")
    history = state.get("history") or []
    if not transform or not state.get("sheets"):
        return {}
    index = next((i for i in reversed(range(len(history))) if history[i].get("node") == "iface"
                  and history[i].get("worldTransform") == transform), None)
    if index is None or history[index].get("drawingPlacements"):
        return {}
    source = sheets._source(state)
    pending = {cid: state["components"][cid] for cid in state["order"]
               if (sheet := state["sheets"].get(cid)) and not sheet.get("baseline")
               and not accepted(state, sheet, state["components"][cid], source)}
    if not pending:
        return {}
    previous = _previous(ctx, history, index)
    if not previous or previous.get("order") != state.get("order") or sheets._source(previous) != source:
        return {}
    restored = {}
    for cid in pending:
        before = (previous.get("built") or {}).get(cid) or {}
        part = (state.get("built") or {}).get(cid) or {}
        sheet = state["sheets"][cid]
        if (sheet != (previous.get("sheets") or {}).get(cid)
                or before.get("sha256") != part.get("sha256") or not part_views.trusted(cid, sheet, part)):
            return {}
        part_views.checked_mesh(cid, part)
        restored[cid] = deepcopy(previous["components"][cid])
    contour_fit.transformed(restored, {}, transform["origin"], transform["scale"])
    if any(sheets.binding(restored[cid], source) != sheets.binding(comp, source) for cid, comp in pending.items()):
        return {}
    return record(previous, restored)
