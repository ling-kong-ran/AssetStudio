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
