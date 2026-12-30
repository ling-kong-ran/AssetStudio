"""Resolve concurrent changes of a shared, explicitly bound finish in the modelling workflow."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ... import ai, solid_surfaces
from ...i18n import tr
from ...store import Problem, file_digest
from .. import gates, inputs
from . import inspection, part_views, seam_repair, sheets, surface_map
from .state import modelling_brief


def pending_reviews(state, specs):
    """When different jobs can revise a common finish, inspect its consumers after publication.

    The lead declares palette keys for modular members. Previous surface bindings may include
    further keys. An unknown scope cannot establish independence. Different surfaces in one
    worker share one published palette, so they do not block each other.
    """
    if not state.get("independentWorkers") or not state.get("modulePlan"):
        return set()
    scopes, writers = {}, {}
    for key, spec in specs.items():
        if spec["graph"] != "module":
            continue
        for cid, member in spec["input"]["members"].items():
            keys = set((member["component"].get("material") or "").split())
            keys.update((member.get("previous") or {}).get("finishIds") or ())
            scopes[cid] = keys
            for finish in keys:
                writers.setdefault(finish, set()).add(key)
    if any(not keys for keys in scopes.values()):
        return set(scopes)
    return {cid for cid, keys in scopes.items() if any(len(writers[k]) > 1 for k in keys)}


def coordinate(state, assignments):
    """One design decision per connected set of rejected material-only modules.

    Use the explicit GLB and comparison identities written by the camera reviewer.
    Older in-flight assignments, manual requests and mixed geometry jobs keep
    their original workers. Only the current ready wave is eligible.
    """
    queue = state.get("workQueue") or {}
    if len(assignments) < 2 or not queue or state.get("repaint") or state.get("finishLocks"):
        return assignments
    by_finish = {}
    edges = {gid: set() for gid, _, _ in assignments}
    groups = {gid: members for gid, _, members in assignments}
    for gid, _, members in assignments:
        used = set()
        for cid, row in members.items():
            job = queue.get(cid) or {}
            part = row.get("previous") or {}
            report = part.get("viewReview") or {}
            faults = report.get("faults")
            if (report.get("finishScope") == "local" or row.get("start") != "mat"
                    or row.get("finishTransfer") or not job.get("finishModelSha256")
                    or part.get("backend") != "procedural" or (part.get("checks") or {}).get("ok") is not True
                    or job["finishModelSha256"] != part.get("sha256") or not job.get("fromComparison")
                    or job["fromComparison"] != report.get("comparisonSha256") or not report.get("studio")
                    or report.get("passed") is not False or not faults or any(f["fix"] != "mat" for f in faults)
                    or row.get("request") != part_views.feedback(faults)):
                break
            part_views.previous_report(row)
            _, bound = inspection.finish_recipe(cid, part)
            used.update(bound)
        else:
            for finish in used:
                other = by_finish.setdefault(finish, gid)
                edges[gid].add(other)
                edges[other].add(gid)

    scheduled, jobs = set(), []
    for gid, title, members in assignments:
        if gid in scheduled:
            continue
        linked, pending = set(), {gid}
        while pending:
            key = pending.pop()
            linked.add(key)
            pending.update(edges[key] - linked)
        scheduled.update(linked)
        if len(linked) == 1:
            jobs.append((gid, title, members))
            continue
        joined = {cid: row for key in sorted(linked) for cid, row in groups[key].items()}
        # Child keys are also directory names. A stable ordinal in the declared set
        # keeps paths short even when many components share this job.
        slot = sorted(groups).index(min(linked))
        jobs.append((f"finish.{slot}", tr("共享材质"), joined))
    return jobs


def _choices(answer, conflicts, options=None):
    keys = {"decisions", "uvLayouts"} if options else {"decisions"}
    if not isinstance(answer, dict) or set(answer) != keys or not isinstance(answer["decisions"], dict):
        if options:
            raise ValueError('Return both "decisions" and "uvLayouts", each as an object.')
        raise ValueError('Return a "decisions" object keyed by each disputed finish ID.')
    if options:
        layouts = answer["uvLayouts"]
        if (not isinstance(layouts, dict) or layouts.keys() != options.keys()
                or any(choice not in ("current", "candidate") for choice in layouts.values())):
            raise ValueError(f'uvLayouts: specify "current" or "candidate" for each of {sorted(options)}.')
    decisions = answer["decisions"]
    if set(decisions) != set(conflicts):
        raise ValueError(f"Decide exactly these finish IDs: {sorted(conflicts)}.")
    selected = {}
    for key, proposals in conflicts.items():
        row = decisions[key]
        if not isinstance(row, dict) or not {"source"} <= row.keys() <= {"source", "patch"}:
            raise ValueError(f"{key}: give source and optionally a patch for this finish only.")
        source = row["source"]
        if not isinstance(source, str) or source not in proposals:
            raise ValueError(f"{key}: source must be one of {sorted(proposals)}.")
        selected[key] = proposals[source]
        if "patch" in row:
            if not isinstance(row["patch"], dict):
                raise ValueError(f"{key}: patch must be an object of finish parameters.")
            _, changed = solid_surfaces.apply_palette_patch({key: selected[key]}, {key: row["patch"]})
            selected[key] = changed[key]
    return selected


def _include_approved(state, built, proposed, locked):
    """A shared revision also changes untouched members. Offer their actual approved finish as another source."""
    from . import plan

    if not state.get("rebuild") or plan._asked_for(state):
        return {}
    previous = state.get("built") or {}
    # During pipelined drawing, built includes all peers that finished in the
    # same wave. Their approved surfaces are not requests to edit them.
    requested = set(state["rebuild"]) | set(state.get("workQueue") or {})
    requested.update(cid for cid, part in built.items() if part.get("sha256") != (previous.get(cid) or {}).get("sha256"))
    approved = {}
    disputed = proposed.keys() - locked.keys()
    if not disputed:
        return {}
    for cid in state["order"]:
        part = previous.get(cid) or {}
        report = part.get("viewReview") or {}
        if (cid in requested or part.get("backend") != "procedural"
                or report.get("passed") is not True or (part.get("checks") or {}).get("ok") is not True):
            continue
        recipe, used = inspection.finish_recipe(cid, part)
        changed = sorted(key for key in used & disputed
                         if any(value != recipe["palette"][key] for value in proposed[key].values()))
        if not changed:
            continue
        part_views.previous_report({"component": state["components"][cid], "previous": part,
                                    "sheet": state["sheets"][cid], "comparison": report.get("comparison")})
        for key in changed:
            proposed[key][cid] = recipe["palette"][key]
        approved[cid] = {"finishes": changed, "modelSha256": part["sha256"],
                         "comparisonSha256": report["comparisonSha256"], "views": report["views"]}
    return approved


def _brief(ctx, state, built, conflicts, base, options, approved):
    current = {**(state.get("built") or {}), **built}
    bound = inspection.bound_finishes({**state, "built": current})
    files, members = {}, {}
    if state.get("conceptPath"):
        files["concept.png"] = Path(state["conceptPath"])
    prior = state.get("built") or {}
    for cid in state["order"]:
        used = sorted(bound.get(cid, set()).intersection(conflicts))
        if not used and cid not in options:
            continue
        comp, sheet = state["components"][cid], state["sheets"][cid]
        members[cid] = {"uses": used, "description": comp.get("description"), "material": comp.get("material"),
                        "request": (state.get("buildFeedback") or {}).get(cid),
                        "modelSha256": current[cid]["sha256"]}
        report = (prior.get(cid) or {}).get("viewReview") or {}
        if board := report.get("comparison"):
            part_views.previous_report({"component": comp, "previous": prior[cid], "sheet": sheet, "comparison": board})
            files[f"comparison_{cid}.png"] = Path(board)
            if reading := report.get("surfaceReadings"):
                files[f"readings_{cid}.json"] = Path(reading["path"])
        else:
            sheets._verify_file(sheet, cid)
            files[f"views_{cid}.png"] = Path(sheet["path"])
    missing = set(conflicts).difference(*(member["uses"] for member in members.values()))
    if missing:
        raise Problem(422, tr("所选材质与当前部件的表面不匹配，请重新选择"), code="WORKFLOW_BAD_SELECTION")
    facts = {"members": members, "proposals": conflicts,
             "current": {key: base[key] for key in conflicts if key in base}}
    text = """Resolve conflicting changes to shared material parameters for this 3D model.
A finish ID is one material across all listed members using it.
Only the disputed material parameters can change. Geometry and all other material parameters stay as supplied.
The comparison_<member>.png boards, where present, are the previous GLB and reference, not a render of the proposals.
views_<member>.png is that member's drawing. Each readings_<member>.json, where present, """ + surface_map.READINGS
    text += """
For each key in proposals, identify one of its source member IDs. Its full proposal is retained unless you also
give a field patch to that proposal. Finish parameters are [sRGB hex, roughness, metallic, surface, emission,
opacity, variation, optional rendering flags]. A patch accepts color, roughness, metallic, surface, clearcoat,
transmission, ior, volume, edge, contact, micro, layers, seed, emission, opacity, variation, alphaMode, alphaCutoff,
doubleSided. Any approved result will be applied to the affected surfaces and inspected again from the actual GLB.
Return {"decisions":{"<finish ID>":{"source":"<member ID>", "patch":{...}}}}. Omit patch to use a proposal unchanged.
"""
    if approved:
        facts["approved"] = approved
        text += """
approved lists untouched members that already passed technical and visual checks with the specified finishes.
Their proposal entries are the exact parameters in those approved models. Their views record the per-angle verdict
for the corresponding comparison_<member>.png. Other entries are proposals from the current workers.
Changing a shared finish replaces it on every bound member and invalidates that member's prior visual review.
"""
    if options:
        facts["uvLayouts"] = {cid: seam_repair.information(built[cid], draft) for cid, draft in options.items()}
        text += """
In addition, uvLayouts lists separate technical corrections to the generated UV coordinates of the specified members.
Their material-only jobs have ended and did not change any UV. Each current file failed seam placement. Each candidate
was rebuilt from the same geometry and surface sources with different UV charts and passed technical checks.
flatVisibleSeamPct measures the percentage of UV cuts on smooth visible areas. Ratio fields quantify distortion
or density variation (1 means equal). Texture placement and tangent-space normals can change when UV charts change.
Give a second top-level key "uvLayouts" mapping each listed member ID to "current" to retain the failed check
or "candidate" to use the measured UV correction. Both choices still require actual renders and visual inspection.
"""
    text += modelling_brief(state) + inputs.add_to_question(ctx.store, state.get("pictures"), files)
    return text + "\n" + json.dumps(facts, sort_keys=True, ensure_ascii=False), files


def _decide(ctx, state, built, conflicts, base, approved):
    options = seam_repair.pending(ctx, state, built, conflicts)
    text, files = _brief(ctx, state, built, conflicts, base, options, approved)
    evidence = {name: file_digest(path) for name, path in files.items()}
    key = hashlib.sha256(json.dumps([text, evidence], sort_keys=True).encode()).hexdigest()

    def check(raw):
        _choices(raw, conflicts, options)
        return raw

    def ask():
        return ai.ask(ctx, text, check, files=files, agent=True).value

    decisions = gates.kept_charge(ctx, "shared-finishes:" + key, ask)
    if any(file_digest(files[name]) != checksum for name, checksum in evidence.items()):
        raise Problem(422, tr("模型已变更，请重新渲染后再审片"), code="WORKFLOW_RENDER_FAILED")
    selected = _choices(decisions, conflicts, options)
    for cid, draft in options.items():
        if decisions["uvLayouts"][cid] == "candidate":
            inspection.read_recipe(cid, built[cid], with_model=True)
            inspection.read_recipe(cid, draft, with_model=True)
            built[cid] = {**built[cid], **draft, "attempts": built[cid]["attempts"], "renders": {}}
            ctx.log(tr("部件 {id} 仅重排 UV，将重新检查几何、材质和各个视角。", id=cid))
    return selected


def publish(ctx, state, built, patches, assignments):
    """A local board can fork its own finish. It cannot write to a shared slot.

    Use a distinct binding even when another owner has not finished yet. Only
    hand a verified transfer of the inspected mesh to the rebinding stage.
    """
    shared, bindings, local = {}, {}, {}
    for cid, patch in patches.items():
        row = assignments.get(cid) or {}
        previous = row.get("previous") or {}
        report = previous.get("viewReview") or {}
        if report.get("finishScope") != "local" or row.get("start") != "mat" or not row.get("comparison"):
            shared[cid] = patch
            continue
        report = part_views.previous_report(row)
        if (not report.get("faults") or any(f["fix"] != "mat" for f in report["faults"])
                or not previous.get("sha256") or built[cid].get("geometrySourceSha256") != previous["sha256"]
                or report.get("palettePatch") != patch or set(patch).intersection(state.get("finishLocks") or {})):
            raise part_views._missing(cid)
        source, used = inspection.finish_recipe(cid, previous)
        if not patch.keys() <= used or any(source["palette"][key] != state["modulePlan"]["palette"][key] for key in patch):
            raise part_views._missing(cid)
        fork, paint = inspection.local_finishes(state, {cid: used}, [cid], patch, independent=True)
        if paint.keys() & local.keys():
            raise part_views._missing(cid)
        bindings.update(fork)
        local.update(paint)
    palette, changes = merge(ctx, state, built, shared) if shared else (state["modulePlan"]["palette"], {})
    for cid in bindings:
        # Apply the scoped transfer once to the reviewed input. Repainting
        # the intermediate worker GLB would lose the exact geometry receipt
        # when the material slot gets its own identifier.
        original = assignments[cid]["previous"]
        if (state.get("built") or {}).get(cid, {}).get("sha256") != original["sha256"]:
            raise part_views._missing(cid)
        built[cid] = {**original, "attempts": built[cid]["attempts"]}
    return {**palette, **local}, {**changes, **local}, bindings


def merge(ctx, state, built, patches):
    """One answer per shared key. Independent workers with identical entries need no arbitration."""
    base = state["modulePlan"]["palette"]
    locked = {**(state.get("finishLocks") or {}), **(state.get("repaint") or {})}
    proposed, changes, conflicts = {}, {}, {}
    for cid, patch in patches.items():
        _, entries = solid_surfaces.apply_palette_patch(base, patch)
        for key, entry in entries.items():
            proposed.setdefault(key, {})[cid] = entry
    approved = _include_approved(state, built, proposed, locked)
    for key, by_member in proposed.items():
        if key in locked:
            changes[key] = locked[key]
        else:
            canonical = {json.dumps(value, sort_keys=True) for value in by_member.values()}
            if len(canonical) == 1:
                identical, = canonical
                changes[key] = json.loads(identical)
            else:
                conflicts[key] = by_member
    if conflicts:
        changes.update(_decide(ctx, state, built, conflicts, base, approved))
    return solid_surfaces.apply_palette_patch(base, changes)
