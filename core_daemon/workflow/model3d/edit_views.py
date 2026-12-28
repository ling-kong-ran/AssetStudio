"""Four views for a model edited through the marked-asset entry.

A glTF mesh is one prototype. Its instances share a drawing. The mesh indices of the original and the
edited file have separate namespaces. The designer and the reviewer explicitly associate each with an aim.
"""
from __future__ import annotations

import json
import shutil
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from ... import agent_files, ai, quality_render, references
from ...delivery_audit import _instances
from ...i18n import tr
from ...motion_edit import _load_glb, _read_accessor
from ...store import Problem, file_digest
from .. import gates, inputs, workshop_steps
from ..types import ResumeDecision, State
from . import part_views, plan, sheet_camera, sheets
from .state import DRAWING_CHOICE, drawing_method


def _changed() -> Problem:
    return Problem(409, tr("模型或四视图已更换，请重新核对要修改的版本"), code="WORKFLOW_MODEL_CHANGED")


def _verify_asset(store, inventory):
    with store.open_asset_path(inventory["assetId"]) as path:
        if file_digest(path) != inventory["sha256"]:
            raise _changed()


def _prototypes(path: Path, scene, sources):
    """Keep all instance transforms in the inventory, but draw each primitive once in the mesh's own axes."""
    doc = _load_glb(path)
    instances, transforms, groups = {}, {}, {}
    for index, node, world, _ in _instances(doc.gltf):
        transforms[index] = world
        instances.setdefault(node["mesh"], []).append({"node": index, "name": node.get("name"), "world": world.tolist()})
    seen = set()
    for (primitive, normals), source in zip(scene, sources, strict=True):
        mesh, index = source.mesh_index, source.primitive_index
        if (mesh, index) in seen:
            continue
        seen.add((mesh, index))
        raw = doc.gltf["meshes"][mesh]["primitives"][index]
        local = _read_accessor(doc, raw["attributes"]["POSITION"], "VEC3")
        if normals is not None:
            normals = quality_render._unit(normals @ transforms[source.node_index][:3, :3])
        groups.setdefault(mesh, []).append((replace(primitive, points=local), normals))
    missing = set(instances) - groups.keys()
    if missing:
        raise ValueError(tr("这些网格没有可供四视图核对的三角面：{ids}", ids=", ".join(map(str, sorted(missing)))))
    for mesh, rows in groups.items():
        points = [prim.points[np.unique(prim.indices)] for prim, _ in rows]
        low = np.min([p.min(axis=0) for p in points], axis=0)
        high = np.max([p.max(axis=0) for p in points], axis=0)
        yield mesh, instances[mesh], rows, low, high


def inventory(ctx, ident: str, role: str) -> dict:
    """Everything is rendered from a single checked asset. No unprotected GLB is left in the workflow folder."""
    folder, records = ctx.new_dir(), {}
    with ctx.store.open_asset_path(ident) as path:
        digest = file_digest(path)
        try:
            sources = []
            scene, low, high = quality_render.load_scene(path, sources=sources)[:3]
            whole = folder / f"{role}.png"
            part_views.write_sheet(part_views.scene_pictures(ctx, scene, low, high), whole)
            for index, instances, pieces, low, high in _prototypes(path, scene, sources):
                key = f"{role}_{index}"
                image = folder / f"{key}.png"
                part_views.write_sheet(part_views.scene_pictures(ctx, pieces, low, high), image)
                records[key] = {"rendered": str(image), "renderSha256": file_digest(image), "sha256": digest,
                                "mesh": index, "instances": instances, "localSize": (high - low).tolist()}
        except (OSError, KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError) as exc:
            raise Problem(422, tr("模型 {id} 无法逐件渲染四视图。{why}", id=ident, why=str(exc)),
                          code="WORKFLOW_VIEW_RENDER") from exc
        if file_digest(path) != digest:
            raise _changed()
    return {"assetId": ident, "sha256": digest, "parts": records, "whole": str(whole), "wholeSha256": file_digest(whole)}


def _files(item, files):
    whole = Path(item["whole"])
    if file_digest(whole) != item["wholeSha256"]:
        raise _changed()
    files[whole.name] = whole
    catalog = {}
    for key, part in item["parts"].items():
        if part["sha256"] != item["sha256"]:
            raise _changed()
        path = part_views.checked_mesh(key, part)
        files[path.name] = path
        catalog[key] = {name: part[name] for name in ("mesh", "instances", "localSize")}
    return catalog


@contextmanager
def isolated(ctx, part):
    """The explicit pairing selects one mesh in the edited GLB. Keep the asset open for both renderers."""
    ident = part["assetId"]
    with ctx.store.open_asset_path(ident) as path:
        if file_digest(path) != part["sha256"]:
            raise _changed()
        sources = []
        scene = quality_render.load_scene(path, sources=sources)[0]
        for index, _, pieces, low, high in _prototypes(path, scene, sources):
            if index == part["mesh"]:
                yield path, pieces, low, high
                if file_digest(path) != part["sha256"]:
                    raise _changed()
                return
    raise _changed()


def supplementary(ctx, part, angles):
    with isolated(ctx, part) as (_, pieces, low, high):
        return part_views.scene_pictures(ctx, pieces, low, high, angles=angles)


def _original(state):
    original = state["editOriginal"]
    if original["assetId"] != state["context"]["assetId"]:
        raise _changed()
    _files(original, {})
    return original


def _source_record(original, source):
    if source is None:
        return {"assetSha256": original["sha256"], "mesh": None}
    part = original["parts"].get(source)
    if not part or part["sha256"] != original["sha256"]:
        raise _changed()
    return {"assetSha256": original["sha256"], "mesh": part["mesh"], "renderSha256": part["renderSha256"]}


def _text_ids(raw, key):
    if not isinstance(raw, list) or not all(isinstance(v, str) and v.strip() for v in raw):
        raise ValueError(f"{key} must list IDs.")
    if len(raw) != len(set(raw)):
        raise ValueError(f"{key} has duplicate IDs.")
    return raw


def design(raw, original):
    if not isinstance(raw, dict) or not isinstance(raw.get("goals"), dict) or not raw["goals"]:
        raise ValueError('Give "goals" keyed by a distinct, nonempty ID per resulting part type.')
    removed = _text_ids(raw.get("remove"), "remove")
    used, goals = list(removed), {}
    for cid, row in raw["goals"].items():
        if not isinstance(cid, str) or not cid.strip() or not isinstance(row, dict) or "source" not in row:
            raise ValueError(f"{cid}: a goal needs a nonempty ID and a source or null.")
        origin, draw = row["source"], row.get("draw")
        if origin is not None:
            if not isinstance(origin, str) or origin not in original:
                raise ValueError(f"{cid}: unknown source {origin}.")
            used.append(origin)
        if not isinstance(draw, bool) or (origin is None and not draw):
            raise ValueError(f"{cid}: draw must be a boolean. Newly added parts require a drawing.")
        description = row.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"{cid}: describe this component and its intended change in description.")
        comp = {"id": cid, "description": description, "details": _text_ids(row.get("details"), "details")}
        if draw:
            size = plan._numbers(row.get("sizeYUp"), 3, "sizeYUp")
            if min(size) <= 0:
                raise ValueError(f"{cid}: a drawing needs positive width, height and depth in metres.")
            comp["placements"] = [{"sizeYUp": size}]
            comp["drawingMethod"] = drawing_method(row.get("drawingMethod"))
        elif "drawingMethod" in row:
            raise ValueError(f"{cid}: drawingMethod applies only to draw=true.")
        goals[cid] = {"source": origin, "draw": draw, "component": comp}
    if set(used) != set(original) or len(used) != len(original):
        raise ValueError("Mention each original exactly once as a source or in remove.")
    return {"goals": goals, "remove": removed}


def _references(store, state):
    pictures = []
    if state.get("referencePath"):
        pictures.append({"path": state["referencePath"], "seconds": None})
    for snip in state.get("snips") or []:
        pictures.append({"path": snip["image"], "seconds": None})
    for number, (_, _, path) in enumerate(agent_files.attachment_files(store, state.get("attachments")), 1):
        for row in references.seen(store, path):
            pictures.append({**row, **({"video": number} if row["seconds"] is not None else {})})
    return pictures


def edit_plan(state: State) -> dict:
    ctx = gates.context()
    original = _original(state) if state.get("editOriginal") else inventory(ctx, state["context"]["assetId"], "original")
    _verify_asset(ctx.store, original)
    files = {}
    catalog = _files(original, files)
    pictures = _references(ctx.store, state)
    brief = {"request": state["prompt"], "marked": state.get("parts") or [], "original": catalog,
             "updatedRequest": state.get("editRequest"), "previousPlan": state.get("editPlan")}
    instruction = """Plan the requested model edit. original.png is the complete model BEFORE editing. Each original ID
has its own four views in <ID>.png in that mesh's local axes. Multiple instances share that ID. All boards contain
iso, top, front and right in reading order. Indices and transforms are from this file only. The marked scope applies.
Give JSON with "goals" keyed by a distinct ID for each resulting component type, including preserved components.
Each goal gives "source" (original ID, null for a new component), "description" (what to retain and what to change),
"details" (list of visible requirements), "draw" (boolean). A new component or one whose intended result cannot be
specified from the original views and instructions requires draw=true and "sizeYUp" [width,height,depth] in metres.
sizeYUp spans the complete local envelope including all projecting features. Local feature sizes belong in details.
For draw=false, the existing views are the pre-edit baseline; the requested changes take priority over the old appearance.
"remove" lists original IDs explicitly removed. Account for each original once, under a goal or in remove.
For draw=true include drawingMethod. Omit it for draw=false.
""" + DRAWING_CHOICE + "\n" + json.dumps(brief, ensure_ascii=False) + inputs.add_to_question(ctx.store, pictures, files)
    result = ai.ask(ctx, instruction, lambda raw: design(raw, catalog), files=files, agent=True).value
    _verify_asset(ctx.store, original)
    _files(original, {})
    drawings = {cid: {**goal["component"], "editSource": _source_record(original, goal["source"])}
                for cid, goal in result["goals"].items() if goal["draw"]}
    previous = state.get("components") or {}
    removed = dict.fromkeys(set(previous) - drawings.keys())
    stale = {cid: None for cid in state.get("sheets") or {} if cid not in drawings or cid not in previous
             or sheets.binding(previous[cid], original["wholeSha256"]) != sheets.binding(drawings[cid], original["wholeSha256"])}
    ctx.log(tr("改前模型有 {n} 种网格，将补画 {m} 份目标四视图。", n=len(catalog), m=len(drawings)),
            picture=Path(original["whole"]))
    return {"editOriginal": original, "editPlan": result, "conceptPath": original["whole"],
            "conceptSource": {"origin": "before", "sha256": original["wholeSha256"]}, "pictures": pictures,
            "components": {**removed, **drawings}, "sheets": stale, "order": list(drawings)}


def drawing_source(state, cid):
    key = state["editPlan"]["goals"][cid]["source"]
    _source_record(state["editOriginal"], key)
    if key is None:
        return None
    origin = state["editOriginal"]["parts"][key]
    return {"path": str(part_views.checked_mesh(key, origin)), "sha256": origin["renderSha256"],
            "componentId": cid, "baseline": origin["sha256"]}


def target(state, cid):
    goal = state["editPlan"]["goals"][cid]
    if goal["draw"]:
        source = _source_record(state["editOriginal"], goal["source"])
        expected = {**goal["component"], "editSource": source}
        if any(state["components"].get(cid, {}).get(key) != value for key, value in expected.items()):
            raise _changed()
        return part_views.checked_sheet(state, cid)
    sheet = drawing_source(state, cid)
    if not sheet:
        raise part_views._missing(cid)
    return sheet


def _targets(state, files):
    facts = {}
    for i, (cid, row) in enumerate(state["editPlan"]["goals"].items(), 1):
        sheet = target(state, cid)
        name = f"goal_{i}.png"
        files[name] = Path(sheet["path"])
        extra = sheet_camera.attach(files, sheet, str(i))
        facts[cid] = {"file": name, "role": "before edit" if sheet.get("baseline") else "new goal",
                      **({"extraViews": extra} if extra else {}),
                      **({"surfaceReference": reference} if (reference := sheet_camera.surface_reference(sheet)) else {}),
                      "source": row["source"], **row["component"]}
    return facts


def for_worker(store, state, folder) -> list[str]:
    if not state.get("editPlan"):
        raise part_views._missing(state["context"]["assetId"])
    original = _original(state)
    _verify_asset(store, original)
    files = {}
    goals = _targets(state, files)
    for cid, goal in goals.items():
        sheet = target(state, cid)
        copies = {goal["file"]: sheet, **{name: sheet["extraViews"][key] for key, name in goal.get("extraViews", {}).items()}}
        for name, source in copies.items():
            copy = folder / name
            shutil.copyfile(files[name], copy)
            if file_digest(copy) != source["sha256"]:
                raise _changed()
    return [
        "- Per-part views (iso, top, front, right in reading order). The user's requested changes take priority over "
        "the BEFORE views. Each new goal is a verified drawing. Preserve the indicated local axes. "
        "Final meshes will be rendered in these views and reviewed independently.",
        json.dumps({"goals": goals, "originals": {key: row["instances"] for key, row in state["editOriginal"]["parts"].items()},
                    "removed": state["editPlan"]["remove"]}, ensure_ascii=False),
    ]


def pairings(raw, goals, candidates):
    if not isinstance(raw, dict) or not isinstance(raw.get("pairs"), dict):
        raise ValueError("Return pairs keyed by goal ID.")
    pairs = raw["pairs"]
    if not all(isinstance(cid, str) and isinstance(value, str) for cid, value in pairs.items()):
        raise ValueError("Each pair must link one goal ID to one candidate ID.")
    missing = _text_ids(raw.get("missing"), "missing")
    extra = _text_ids(raw.get("extra"), "extra")
    for keys, other, expected, role in ((pairs.keys(), missing, goals, "goal"), (pairs.values(), extra, candidates, "candidate")):
        listed = [*keys, *other]
        if set(listed) != set(expected) or len(listed) != len(expected):
            raise ValueError(f"Account for each {role} ID exactly once.")
    return {"pairs": pairs, "missing": missing, "extra": extra}


def _result(ctx, made):
    """MCP tools can save intermediates. Multiple saved IDs need an explicit selection before any review."""
    ids = made["ids"]
    if len(ids) == 1:
        return ids[0]

    def selected(raw):
        if not isinstance(raw, dict) or raw.get("assetId") not in ids:
            raise ValueError("Identify the final assetId explicitly from the worker's report and the listed IDs.")
        return raw["assetId"]

    question = ("The worker saved several models. Which ID does the worker identify as the result of the request? "
                "Return JSON with that assetId. If the result is ambiguous, say so in a note instead.\n"
                + json.dumps({"ids": ids, "report": made["reply"]}, ensure_ascii=False))
    return ai.ask(ctx, question, selected, agent=True).value


def edit_match(state: State) -> dict:
    ctx = gates.context()
    if not state["made"]["ids"]:
        return {"editInspection": {}, "viewBatch": []}
    ident = _result(ctx, state["made"])
    current = inventory(ctx, ident, "candidate")
    files = {}
    goals = _targets(state, files)
    catalog = _files(current, files)
    request = {"goals": goals, "candidates": catalog, "request": state["prompt"], "latest": state.get("editRequest")}
    instruction = """Associate the verified goals with the resulting GLB. candidate.png is the edited assembly.
Each candidate ID has four views in <ID>.png (iso, top, front, right). The candidate and the original have
independent indices. Identify correspondence using the images and the requested changes. A difference in geometry
or finish is evaluated later in the separate visual checks. Output JSON with "pairs" mapping goal IDs to candidate
IDs, "missing" listing unmatched goals, "extra" listing unmatched candidate IDs. Account for all IDs exactly once.
""" + json.dumps(request, ensure_ascii=False) + inputs.add_to_question(ctx.store, state["pictures"], files)
    result = ai.ask(ctx, instruction, lambda raw: pairings(raw, goals, catalog), files=files, review=True, agent=True).value
    _verify_asset(ctx.store, current)
    _files(current, {})
    _targets(state, {})
    return {"made": {**state["made"], "id": ident, "ids": [ident]},
            "editInspection": {**current, **result}, "viewBatch": list(result["pairs"])}


def assignment(state, cid):
    current = state["editInspection"]
    part = current["parts"][current["pairs"][cid]]
    part_views.checked_mesh(cid, part)
    return {"component": state["editPlan"]["goals"][cid]["component"], "part": {**part, "assetId": current["assetId"]},
            "sheet": target(state, cid), "pictures": state["pictures"],
            "prompt": state["prompt"], "request": state.get("editRequest")}


def _verified_reports(state):
    inspection, reports = state["editInspection"], state["editReports"]
    try:
        pairings(inspection, state["editPlan"]["goals"], inspection["parts"])
    except (ValueError, KeyError, TypeError) as exc:
        raise part_views._missing(inspection["assetId"]) from exc
    if (set(reports) != set(inspection["pairs"]) or state["made"]["id"] != inspection["assetId"]
            or state["made"]["ids"] != [inspection["assetId"]]):
        raise part_views._missing(inspection["assetId"])
    _verify_asset(gates.context().store, inspection)
    _original(state)
    _files(inspection, {})
    _targets(state, {})
    for cid, report in reports.items():
        item = assignment(state, cid)
        part_views.checked_report(cid, item, report)
    return reports


def check(state: State) -> dict:
    result = workshop_steps.check(state)
    if not result.get("made", state["made"])["ids"]:
        return result
    report = result["report"]
    inspection = state["editInspection"]
    problems = report["problems"]
    for cid in inspection["missing"]:
        problems.append({"code": "views.missing", "text": tr("结果里缺少部件 {id}，请按目标四视图补齐。", id=cid)})
    for cid in inspection["extra"]:
        problems.append({"code": "views.extra", "text": tr("结果里的网格 {id} 与设计中的部件不对应。", id=cid)})
    for cid, reviewed in _verified_reports(state).items():
        report["items"].append({"id": cid, "label": tr("{id} 四视图对照", id=cid), "imagePath": reviewed["comparison"],
                                "status": "pending" if reviewed["passed"] else "warning"})
        for row in reviewed["faults"]:
            problems.append({"code": f"views.{row['view']}",
                             "text": tr("{id} 的 {view} 视图需要修正：{what}", id=cid, view=row["view"], what=row["what"])})
    return result


def _view_problems(state):
    current = state.get("editInspection")
    return bool(current and (current["missing"] or current["extra"]
                             or any(not row["passed"] for row in state["editReports"].values())))


def validate_check(decision, state):
    workshop_steps.validate_check(decision, state)
    if decision["action"] == "approve" and _view_problems(state) and decision.get("sourceChannel") != "autopilot":
        raise Problem(422, tr("四视图对照未通过，请按检查结果修正后再确认"), code="WORKFLOW_VIEWS_MISMATCH")


def apply_check(state: State, decision: ResumeDecision) -> dict:
    result = workshop_steps.apply_check(state, decision)
    if result.get("again"):
        if decision.get("sourceChannel") != "autopilot":
            result["editRequest"] = "\n".join(filter(None, [state.get("editRequest"), result["corrections"]]))
            result["replanEdit"] = True
        else:
            result["replanEdit"] = False
    elif state["made"]["ids"]:
        _verified_reports(state)
        if _view_problems(state) or not state["report"]["checked"]:
            result["passed"] = False
    return result


def route_check(state: State):
    if state.get("again") and state.get("replanEdit"):
        return "edit_plan"
    return workshop_steps.route_check(state)
