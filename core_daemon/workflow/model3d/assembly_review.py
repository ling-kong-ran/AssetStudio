"""One independent visual assessment with per-prototype evidence.

A successful programmatic check is not a visual acceptance. The worker
sends actual isolated views; the reviewer sees the assembly and the views
together. Revisiting a failed area does not re-run the other workers.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from ...i18n import current_locale
from ...store import file_digest
from . import review_decision, surface

MODE = "assembly-v1"
AXES = ("silhouette", "spatial", "geometry", "materials", "lighting")
PROBLEMS = set(review_decision.KINDS)
BRIEF_RESULTS = ("met", "change", "unclear")
COMPARISONS = ("materialChange", "overallChange")
CHANGE_RESULTS = ("better", "equal", "worse", "unclear")


def assessment_schema(views, compare=False):
    """Only photographs of this version can substantiate a score. Never use the reference as proof."""
    lit = [k for k in views if k in ("viewerPbr", "studioLight", "conceptCamera")]
    items = {}
    for key in ("brief", "score", *AXES):
        available = lit if lit and key in ("materials", "lighting") else list(views)
        if key == "materials" and "viewerPbr" in lit:
            available = ["viewerPbr"]
        fields = {"view": {"type": "string", "enum": available}, "note": {"type": "string"}}
        if key == "brief":
            fields["status"] = {"type": "string", "enum": list(BRIEF_RESULTS)}
        items[key] = {"type": "object", "properties": fields, "required": list(fields)}
    if compare:
        for key in COMPARISONS:
            fields = {"view": {"type": "string", "enum": ["viewerPbr"]}, "note": {"type": "string"},
                      "status": {"type": "string", "enum": list(CHANGE_RESULTS)}}
            items[key] = {"type": "object", "properties": fields, "required": list(fields)}
    return {"type": "object", "required": list(items), "properties": items}


def assessment_instructions(views, compare=False):
    schema = assessment_schema(views, compare)["properties"]
    comparison = """
baseline.png is the previously retained render at the same view and light. Only compare it to viewerPbr.
For materialChange (surface appearance) and overallChange (whole image), add status: "better" (current
closer to the concept), "equal" (no discernible gain or loss), "worse" (current further from the concept)
or "unclear" (comparison inconclusive). Use view "viewerPbr" for both. A visible regression also belongs
in issues for its affected component. The baseline itself is neither the target nor evidence about other views.
""" if compare else ""
    return f"""
The user's request and the concept image are separate evidence. Details in an automatically generated concept
are not additional instructions from the user.
The top-level "score" is overall visual correspondence to the concept, independent of the five "grades"
({', '.join(AXES)}). All six numbers use 0..10. No arithmetic formula connects them. A reported defect
is checked separately from the numbers. A request can be fulfilled even when a detail differs from a concept.
Include "assessment" with these required keys: {', '.join(schema)}.
Each entry is an object with "view" (one current render ID) and "note" (the visible basis for this judgment,
in {current_locale()}). The "brief" entry also has "status": "met" if the visible result satisfies the user's
request, "change" if it contradicts the request, "unclear" if the evidence cannot establish this. This judgment
does not grant technical approval. "score" explains the overall result. Use actual images to distinguish
surface appearance from a change in illumination. The lighting grade describes the photograph, not a property
of the mesh. A material parameter or a diagnostic base-colour pass alone cannot verify appearance.
Current view IDs: {json.dumps(list(views))}. For materials use {json.dumps(schema["materials"]["properties"]["view"]["enum"])}.
For lighting use {json.dumps(schema["lighting"]["properties"]["view"]["enum"])}.
{comparison}
"""


def _evidence(raw, views, compare):
    """Separate invalid fields from the parts of the judgment already supplied."""
    data = raw.get("assessment")
    fields = assessment_schema(views, compare)["properties"]
    if not isinstance(data, dict):
        data = {}
    if data.keys() - fields.keys():
        raise ValueError("assessment requires exactly: " + ", ".join(fields))
    kept, missing = {}, {}
    for key, spec in fields.items():
        props = spec["properties"]
        item = data.get(key)
        if not isinstance(item, dict):
            item = {}
        if item.keys() - props.keys():
            raise ValueError(f"assessment.{key} requires exactly: " + ", ".join(props))
        kept[key] = {}
        for name, prop in props.items():
            value = item.get(name)
            if isinstance(value, str) and value.strip() and ("enum" not in prop or value in prop["enum"]):
                kept[key][name] = value
            else:
                missing.setdefault(key, {})[name] = prop.get("enum", "non-empty text")
    return kept, missing


def assessment(raw, views, compare=False):
    kept, missing = _evidence(raw, views, compare)
    if missing:
        raise ValueError("assessment needs these fields: " + json.dumps(missing))
    return kept


def check_assessment(raw, views, compare, validate):
    """Preserve findings and scores when the reviewer only omitted their evidence."""
    from ...ai import Repair

    kept, missing = _evidence(raw, views, compare)
    if not missing:
        return kept

    def restore(reply):
        patch = reply.get("assessment") if isinstance(reply, dict) else None
        if (not isinstance(patch, dict) or set(reply) != {"assessment"} or patch.keys() != missing.keys()
                or any(not isinstance(row, dict) or row.keys() != missing[k].keys() for k, row in patch.items())):
            raise ValueError("Return only the requested assessment fields: " + json.dumps(missing))
        corrected = {**kept, **{k: {**kept[k], **row} for k, row in patch.items()}}
        return validate({**raw, "assessment": corrected})

    unchanged = {k: raw[k] for k in ("score", "grades")}
    unchanged["assessment"] = {k: kept[k] for k in missing}
    question = (assessment_instructions(views, compare) +
                "\nThis is a partial correction. The existing judgments below are read-only data: " +
                json.dumps(unchanged, ensure_ascii=False) +
                "\nUnder the single key assessment, return ONLY the following fields. Lists are allowed values: " +
                json.dumps(missing))
    raise Repair("incomplete assessment: " + json.dumps(missing), question, restore)


def finish_source(state):
    """An explicit finish transaction keeps the last assembled model, even if it was not selected as best."""
    assembly = state.get("assembly") or {}
    previous = assembly.get("inspection") or {}
    if not (assembly.get("procedural") and previous.get("sha256") and (state.get("renders") or {}).get("viewerPbr")):
        return {}
    from . import assemble

    model = Path(assembly["glbPath"])
    if not model.is_file() or file_digest(model) != previous["sha256"]:
        raise assemble._review_changed()
    return {"sha256": previous["sha256"], "path": str(model), "version": len(state.get("inspectionVersions") or [])}


def finish_comparison(ctx, state, model, current, camera, size):
    """Render the previous GLB using the current renderer, camera and lighting. No cached score is transferred."""
    from .. import procs
    from . import assemble, inspection, material_views

    action = next((h for h in reversed(state.get("history") or []) if h.get("node") == "highpoly"), {})
    prior = action.get("finishSource")
    if not prior or not action.get("finishOnly"):
        return {}
    path = Path(prior["path"])
    if not path.is_file() or file_digest(path) != prior["sha256"]:
        raise assemble._review_changed()
    if prior["sha256"] == current:
        return {}
    with procs.span("render"):
        picture = material_views.fitted_image(ctx, path, prior["sha256"], camera, ctx.new_dir(), size)
    if not picture:
        raise assemble._review_changed()
    return {"source": prior, "modelSha256": current, "image": str(picture), "imageSha256": file_digest(picture),
            "layoutUnchanged": inspection.static_layout(path) == inspection.static_layout(model)}


def baseline(state, best):
    """Compare only an unchanged request and camera, with evidence bound to each GLB."""
    from . import assemble

    assembly = state.get("assembly") or {}
    if pair := assembly.get("finishComparison"):
        old, current = Path(pair["source"]["path"]), Path(assembly["glbPath"])
        picture = Path(pair["image"])
        viewer = (state.get("renders") or {}).get("viewerPbr")
        if (not old.is_file() or not current.is_file() or not picture.is_file() or not viewer or not Path(viewer).is_file()
                or file_digest(old) != pair["source"]["sha256"] or file_digest(current) != pair["modelSha256"]
                or file_digest(picture) != pair["imageSha256"] or file_digest(Path(viewer)) != pair["viewerSha256"]):
            raise assemble._review_changed()
        return picture
    if not (best and state.get("masterOnly") and best.get("camera") == state.get("camera")
            and best.get("referenceSha256") and best["referenceSha256"] == (state.get("conceptSource") or {}).get("sha256")
            and "viewerPbr" in (state.get("renders") or {}) and "viewerPbr" in (best.get("renders") or {})):
        return None
    previous = best["assembly"]
    bound = previous.get("reviewInputs") or {}
    current = state["assembly"]["reviewInputs"]
    path = Path(best["renders"]["viewerPbr"])
    if (not bound or bound != best["verdict"].get("reviewInputs")
            or not path.is_file() or file_digest(path) != bound["renderSha256"].get("viewerPbr")
            or file_digest(Path(previous["glbPath"])) != bound["modelSha256"]):
        raise assemble._review_changed()
    if bound["modelSha256"] == current["modelSha256"]:
        return None
    return path


def concerns(verdict):
    data = verdict.get("assessment") or {}
    return [data[key]["note"] for key in COMPARISONS if key in data and data[key]["status"] in ("worse", "unclear")]


def approved(verdict):
    """A visual vote cannot overrule missing evidence or a rejected independent check."""
    assessment = verdict.get("assessment")
    return bool(review_decision.accepted(verdict)
                and ("assessment" not in verdict or (isinstance(assessment, dict)
                     and (assessment.get("brief") or {}).get("status") == "met"))
                and not concerns(verdict)
                and (verdict.get("mediaReview") or {}).get("decision") not in ("revise", "unavailable"))


def checked_grades(raw):
    grades = raw.get("grades")
    if (not isinstance(grades, dict) or set(grades) != set(AXES)
            or any(type(x) not in (int, float) or not 0 <= x <= 10 for x in grades.values())):
        raise ValueError("grade each axis: " + ", ".join(AXES) + " with numbers from 0 to 10")
    return grades


def queue(state):
    """Repair broken output once. Defer all aesthetic decisions to the whole-model review."""
    from . import module_build
    from .assemble import _max_rework

    best = dict(state.get("best") or {})
    history = list(state.get("history") or [])
    active = state.get("corrections") or state["members"]
    urgent = {}
    for cid in active:
        part = state["drafts"][cid]
        candidate = {**part, "renders": state["previews"], "review": {"pending": True, "mode": MODE}}
        ok = part["checks"]["ok"]
        previous = best.get(cid)
        if ok or not previous or not previous["checks"]["ok"]:
            best[cid] = candidate
        else:
            best[cid] = {**previous, "attempts": part["attempts"]}
        if (
            not ok
            and state["round"] == 1
            and not state["members"][cid].get("assemblyRevision")
            and not module_build.locked_contact_faults(state["members"][cid], part)
            and not module_build.misplaced(state, cid, part)
            and part["attempts"] <= _max_rework()
        ):
            urgent[cid] = part["checks"]["issues"]
        history.append(
            {"member": cid, "round": state["round"], "sha256": part["sha256"], "checks": ok, "pendingReview": True}
        )
    return {"best": best, "drafts": best, "corrections": urgent, "history": history, "previews": state["previews"]}


def _isolated(state, cid, part):
    """Reuse an affirmative observation only with the exact rendered prototype and its full evidence."""
    from . import part_views

    record = part.get("viewReview") or {}
    unit, proof = record.get("prototype"), record.get("featureProof")
    review = part.get("review") or {}
    if (not unit or not proof or not record.get("studio") or not record.get("inspectionInput")
            or not record.get("passed") or not state.get("conceptPath") or not part.get("checks", {}).get("ok")
            or (review and not (review.get("pending") or (review.get("accept") and review.get("prototypeReceipt"))))
            or state.get("context") or state.get("inputKind") == "edit"):
        return None
    sheet, comp = state["sheets"][cid], state["components"][cid]
    score = unit.get("score")
    if (unit.get("visualPass") is not True or type(score) not in (float, int)
            or not 0 <= score <= 10 or proof.get("shots")):
        return None
    checks = surface._checklist({"component": comp})
    if (not part_views._uses_projection(sheet, part)
            or not all(item in proof["items"] for item in checks)
            or record.get("inspectionReceipt") != part_views._receipt(record)
            or review.get("prototypeReceipt", record["inspectionReceipt"]) != record["inspectionReceipt"]):
        return None
    given = {**state, "sheet": sheet, "component": comp, "previous": part,
             "comparison": record["comparison"], "request": (state.get("viewRequests") or {}).get(cid),
             "finishLocks": part_views._bound_locks(state, part)}
    if part_views.prototype_input(given) != unit.get("input"):
        return None
    part_views.previous_report(given)
    if any(proof["responses"][item["id"]]["status"] != "match" for item in checks):
        return None
    observed = [{"id": item["id"], "present": "yes"} for item in checks]
    result = surface._check_review({"visualPass": unit["visualPass"], "score": score,
                                    "checklist": observed, "issues": []}, checks)
    return {**result, "prototypeReceipt": record["inspectionReceipt"], "sha256": part["sha256"]}


def _accepted(state, cid, part):
    review = part.get("review") or {}
    if (review_decision.accepted(review) and review.get("mode") == MODE and not review.get("prototypeReceipt")
            and review.get("sha256") == part["sha256"] and part.get("checks", {}).get("ok")):
        return review
    return _isolated(state, cid, part)


def _surface_context(state, palette, files, ctx):
    """Present live face bindings, without conflating prior copies with shared surfaces."""
    from ... import shared_files
    from . import assemble, inspection

    parts = assemble._active(state)
    if ctx is None or not parts or not all(
            ((state.get("built") or {}).get(cid) or {}).get("finishIds") for cid in parts):
        return palette, ""
    bound = inspection.bound_finishes(state)
    used = set().union(*bound.values())
    if set(bound) != set(parts) or not used or not used.issubset(palette):
        return palette, ""
    copies = {}
    for event in state.get("history") or []:
        for cid, changes in (event.get("finishBindings") or {}).items():
            if cid in bound:
                origins = copies.setdefault(cid, {})
                for old, new in changes.items():
                    origins[new] = origins.get(old, old)
    rows = {cid: {key: copies.get(cid, {}).get(key) for key in sorted(ids)} for cid, ids in bound.items()}
    note = ("\nActual face bindings by member: keys are current finish IDs. A non-null value records the "
            "original source ID of a local copy. Only identical current IDs share edits. "
            + json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
    if used != palette.keys():
        path = ctx.new_dir() / "assembly_palette.json"
        shared_files.write_text(path, json.dumps(palette, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
        files[path.name] = path
        note += "\nThe complete palette including unbound entries is available in assembly_palette.json."
    return {key: value for key, value in palette.items() if key in used}, note


def requested(state, files, ctx=None):
    """Reuse a review only for an accepted, byte-identical unchanged prototype."""
    lists = {}
    surfaces = {}
    assignments = {}
    comparisons = {}
    sheets = {}
    for cid in state.get("order", []):
        part = (state.get("built") or {}).get(cid) or {}
        if not part.get("sha256"):
            continue
        open_rows = (part.get("viewReview") or {}).get("later") or []
        if _accepted(state, cid, part) and not open_rows:
            continue
        if open_rows:
            surfaces[cid] = {"findings": [row["what"] for row in open_rows],
                             **({"proposed": values} if (values := part["viewReview"].get("proposedFinishes")) else {})}
        lists[cid] = surface._checklist({"component": state["components"][cid]})
        record = part.get("viewReview") or {}
        if record.get("studio") and record.get("comparison"):
            from . import part_views

            part_views.previous_report({"component": state["components"][cid], "sheet": state["sheets"][cid],
                                        "previous": part, "comparison": record["comparison"]})
            name = f"comparison_{len(comparisons) + 1}.png"
            files[name] = Path(record["comparison"])
            comparisons[cid] = name
            continue
        path = part.get("renders", {}).get("sheet")
        if path and Path(path).is_file():
            name = sheets.setdefault(path, f"unit_{len(sheets) + 1}.png")
            files[name] = Path(path)
            assignments[cid] = name
    data = {
        k: {**({"comparison": comparisons[k]} if k in comparisons else {"view": assignments.get(k)}),
            "flagCount": len(rows), "checks": [x["text"] for x in rows]}
        for k, rows in lists.items()
    }
    instruction = """
Examine every member in the assembled renders against the original concept and brief, including its visibility,
position, relationships, shape and finish. Include seen and note for each. Report any discrepancies even when
the isolated prototype was reviewed separately. Occlusion in an assembly can hide geometry.
"""
    if surfaces:
        instruction += ("""
The isolated reviews of these members left surface differences open, because the finishes of all members are changed here
together. Check each on this model. Report the ones that are visible as "mat" issues. "proposed" holds finish values that the
isolated review suggested. """ + json.dumps(surfaces, ensure_ascii=False) + "\n")
    if lists:
        instruction += """
Unit views (first angle, opposite, front, side) show one module alone, with repeated mechanisms ONCE. They tell missing geometry
from hidden geometry. There are no neighbours and no lighting in these diffuse views.
When a comparison is attached instead, each row starts with that part's drawing and the current GLB in studio light.
Remaining columns are diagnostics. The drawing can share errors with its model. Assess the full assembly against
the original concept and brief. The isolated render shows which visible surfaces belong to this part.
For each id listed below include "features" (one Y, N or ? per check, in order), "score" (0-10, correspondence to the
concept) and "visualPass" (boolean for this part against the brief and renders) inside its parts entry beside "seen"
and "note". The member decision covers its local geometry and surface. A placement discrepancy concerns
the assembly only. Explain each failed part in issues. Top-level visualPass concerns the assembled result.
? is for what is hidden. Every N needs an issue that says what is wrong.
Feature checks per prototype (in order):
""" + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    instruction += """
"kind" of an issue is "opening" for a hole through surfaces that should be closed, "penetration" for visible
intersections, "motion" for obstructed travel, "texture" for missing or broken maps, and "other" for everything else.
"from" is "mat" when the surface that is there needs another finish or another value of a shared one (name the finish and the
layer), and "shape" when geometry is added or changed, also for a feature that glows.
One issue for each member and cause, with the dimensions or features it is about: whoever changes the member reads only this.
"priority" is "critical" for broken structure or motion, "major" for a difference that is seen when the whole
model is seen, or "minor" for one that is seen only from close up.
Include the two reference grades at top level: "score" (whole model, 0..10) and "grades" (five independent 0..10 judgments of how close the
model is to the concept, with keys silhouette, spatial, geometry, materials, lighting).
The separate single-camera measurement is not a model quality grade.
"""
    palette = (state.get("modulePlan") or {}).get("palette")
    if palette:
        palette, bindings = _surface_context(state, palette, files, ctx)
        instruction += (
            "\nShared finishes [sRGB, roughness, metallic, surface controls, emission, coverage, variation]."
            " A material correction names the finish that is there, or the one that replaces it. "
            + json.dumps(palette, separators=(",", ":")) + bindings
        )
    return lists, instruction


def repair_fields(raw, lists, validate_full):
    """Keep accepted fields intact. Ask only for absent or malformed evidence.

    No inferred Y or missing-item padding. A new negative finding must be
    explained and is additive to the original reviewer findings.
    """
    from ...ai import Repair

    if not isinstance(raw.get("parts"), dict) or not isinstance(raw.get("issues", []), list):
        return
    existing = {i.get("componentId") for i in raw.get("issues", [])
                if isinstance(i, dict) and i.get("from") != "placement" and not review_decision.recorded(i)}
    problems = {}
    for cid, checks in lists.items():
        row = raw["parts"].get(cid)
        if not isinstance(row, dict):
            row = {"seen": row} if type(row) is int else {}
        flags = row.get("features")
        if isinstance(flags, list) and all(isinstance(v, str) and len(v) == 1 for v in flags):
            flags = "".join(flags)
            raw["parts"][cid] = {**row, "features": flags}
        text = "".join(flags.upper().split()) if isinstance(flags, str) else ""
        fields = []
        if type(row.get("seen")) is not int or row["seen"] < 0:
            fields.append("seen")
        if type(row.get("score")) not in (float, int) or not 0 <= row["score"] <= 10:
            fields.append("score")
        if len(text) != len(checks) or set(text) - set("YN?"):
            fields.append("features")
        if type(row.get("visualPass")) is not bool:
            fields.append("visualPass")
        if cid not in existing and ("N" in text or row.get("visualPass") is False):
            fields.append("issue")
        if fields:
            problems[cid] = {
                "fields": fields,
                "previous": row,
                "flagCount": len(checks),
                "checks": [x["text"] for x in checks],
            }
    grades = raw.get("grades")
    if not isinstance(grades, dict) or grades.keys() - set(AXES):
        grades = {}

    def valid(score):
        return type(score) in (int, float) and 0 <= score <= 10

    axes = [key for key in AXES if not valid(grades.get(key))]
    shape_missing = not valid(raw.get("score"))
    decision_missing = type(raw.get("visualPass")) is not bool
    if not problems and not axes and not shape_missing and not decision_missing:
        return

    def restore(reply):
        patches = reply.get("repair", {})
        extra = {}
        if axes:
            patch = reply.get("grades")
            if not isinstance(patch, dict) or set(patch) != set(axes) or not all(valid(x) for x in patch.values()):
                raise ValueError(f"give numeric grades only for {axes}")
            extra["grades"] = {**grades, **patch}
        if shape_missing:
            if not valid(reply.get("score")):
                raise ValueError("give a numeric overall visual correspondence score from 0 to 10")
            extra["score"] = reply["score"]
        if decision_missing:
            extra["visualPass"] = review_decision.visual(reply)
        if set(reply) - {"repair"} - extra.keys():
            raise ValueError("preserve all other review fields")
        if not isinstance(patches, dict) or set(patches) != set(problems):
            raise ValueError("return a correction for each listed review entry")
        parts = dict(raw["parts"])
        issues = list(raw.get("issues") or [])
        for cid, patch in patches.items():
            fields = set(problems[cid]["fields"])
            if not isinstance(patch, dict) or (fields - set(patch)) or set(patch) - fields - {"issue"}:
                raise ValueError(f"{cid}: restore only the requested review fields")
            parts[cid] = {**problems[cid]["previous"], **{k: v for k, v in patch.items() if k != "issue"}}
            if "issue" in patch:
                if not isinstance(patch["issue"], dict):
                    raise ValueError("give an issue with what and from")
                issues.append({**patch["issue"], "componentId": cid})
        return validate_full({**raw, "parts": parts, "issues": issues, **extra})

    request = "Review only these incomplete fields against the attached images. Return one JSON object. "
    if decision_missing:
        request += 'Include top-level "visualPass" for the whole model. ' + review_decision.GUIDE
    if shape_missing:
        request += 'Include top-level "score" for how close the whole model is to the concept, a number from 0 to 10. '
    if axes:
        request += 'Include top-level "grades" with 0..10 scores only for these keys: ' + ", ".join(axes) + ". "
    if problems:
        request += (
            "Use this form for incomplete member observations: "
            '{"repair":{"member_id":{"features":"YN?","issue":{"what":"reason","from":"shape"}}}}. '
            "Provide only the requested fields. Integer seen is the observed count. Score is 0..10. "
            "visualPass is a boolean for the member against the brief and renders. "
            "Give exactly flagCount Y/N/? characters in order. A missing feature or failed visual review without an "
            "existing issue needs a local issue with from=shape or mat. Preserve valid observations. "
            + json.dumps(problems, ensure_ascii=False, separators=(",", ":"))
        )
    missing = [*problems, *axes] + (["score"] if shape_missing else []) + (["visualPass"] if decision_missing else [])
    raise Repair("incomplete review fields: " + ", ".join(missing), request, restore)


def checked_finishes(raw, palette, locks, validate_full):
    """A malformed finish does not invalidate the critic's observations or other finish edits."""
    from ... import ai, solid_surfaces

    changes = raw["palettePatch"]
    if not isinstance(changes, dict):
        raise ValueError("palettePatch must be an object mapping finish IDs to updates")
    accepted, problems = {}, {}
    for key, value in changes.items():
        try:
            _, entries = solid_surfaces.apply_palette_patch(palette, {key: value})
            if key in locks and entries[key] != locks[key]:
                raise ValueError(f"{key}: the user chose this finish. Leave its parameters unchanged.")
            accepted.update(entries)
        except ValueError as exc:
            problems[key] = {"submitted": value, "current": palette.get(key), "error": str(exc)}
    if not problems:
        return accepted

    def restore(reply):
        if not isinstance(reply, dict) or set(reply) != {"palettePatch"}:
            raise ValueError("return only palettePatch")
        patch = reply["palettePatch"]
        if not isinstance(patch, dict) or patch.keys() != problems.keys():
            raise ValueError(f"correct only these finish entries: {sorted(problems)}")
        return validate_full({**raw, "palettePatch": {**changes, **patch}})

    task = (
        'Correct only the rejected finish entries. Return {"palettePatch":{"<listed ID>":<corrected entry>}}. '
        'The earlier observations and all other fields are retained. ' + solid_surfaces.patch_format()
        + "\n" + json.dumps(problems, ensure_ascii=False, separators=(",", ":"))
    )
    raise ai.Repair("; ".join(item["error"] for item in problems.values()), task, restore)


def editable_shapes(state, files, ctx):
    """Make indexed operations available on demand, without embedding the whole scene in the prompt."""
    from . import inspection, module_build

    docs, sources = {}, {}
    for cid in state["order"]:
        part = (state.get("built") or {}).get(cid) or {}
        if (part.get("backend") != "procedural" or not part.get("constructionSha256")
                or (part.get("checks") or {}).get("ok") is not True
                or not (part.get("viewReview") or {}).get("passed")):
            continue
        recipe = inspection.read_recipe(cid, part, with_model=True)
        docs[cid] = {"previous": dict(enumerate(recipe["solids"])), "sizeMetres": recipe["size"],
                     "finishes": list(recipe["palette"]), "bound": part.get("finishIds") or []}
        sources[cid] = {"solids": recipe["solids"], "sha256": part["constructionSha256"],
                        "modelSha256": part["sha256"],
                        "finishes": {k: recipe["palette"][k] for k in part.get("finishIds") or []}}
    if sources:
        from ... import shared_files

        path = ctx.new_dir() / "assembly_geometry.json"
        shared_files.write_text(path, json.dumps({"parts": docs, "fields": module_build.PATCH_FIELDS,
                                                 "operations": module_build.OPERATIONS},
                                                ensure_ascii=False, allow_nan=False, separators=(",", ":")))
        files[path.name] = path
    return sources


def shape_proposals(raw, verdict, sources):
    """Only an explicit geometry finding may authorize an edit to the inspected prototype."""
    from ... import solid_surfaces
    from . import part_views

    patches = raw.get("shapePatches", {})
    if not isinstance(patches, dict) or not patches.keys() <= sources.keys():
        raise ValueError("shapePatches must be keyed by an id in assembly_geometry.json.")
    proposals = {}
    for cid, patch in patches.items():
        changes = [i for i in verdict["issues"] if i["componentId"] == cid]
        kinds = {i["from"] for i in changes}
        if ("shape" not in kinds or kinds - {"shape", "mat"} or cid in verdict["missing"]
                or not isinstance(patch, dict)):
            raise ValueError(f"{cid}: shapePatches needs a shape finding on an existing part.")
        local = {}
        if "palettePatch" in patch:
            values = patch["palettePatch"]
            finishes = sources[cid]["finishes"]
            if ("mat" not in kinds or not isinstance(values, dict) or not values.keys() <= finishes.keys()
                    or values.keys() & (verdict.get("palettePatch") or {}).keys()):
                raise ValueError(f"{cid}: a local palettePatch needs a mat finding and distinct bound finishes.")
            _, local = solid_surfaces.apply_palette_patch(finishes, values)
            if solid_surfaces.palette_changes(finishes, local).keys() != local.keys():
                raise ValueError(f"{cid}: each local finish must change.")
            patch = {k: v for k, v in patch.items() if k != "palettePatch"}
        shared = {}
        if "mat" in kinds and not local and not part_views.rebinds_finish(patch):
            # The reviewer can supply one shared correction alongside indexed
            # geometry edits. Require actual changes on this prototype's surfaces.
            bound = sources[cid]["finishes"]
            edits = {k: v for k, v in (verdict.get("palettePatch") or {}).items() if k in bound}
            if edits:
                changed = solid_surfaces.palette_changes(bound, edits)
                shared = {k: deepcopy(edits[k]) for k in changed}
            if not shared:
                raise ValueError(f"{cid}: a mixed repair needs a change to a bound finish or a finish assignment edit.")
        proposals[cid] = {**part_views.checked_shape_patch(patch, sources[cid]),
                          **({"sharedFinishes": shared} if shared else {}),
                          **({"palettePatch": local} if local else {}),
                          "modelSha256": sources[cid]["modelSha256"]}
    return proposals


def _observed_part(state, cid):
    """Verify the join receipt, independently of any requested edits to this or other parts."""
    from . import part_views

    part = (state.get("built") or {}).get(cid) or {}
    observation = part.get("viewReview") or {}
    if not ((part.get("checks") or {}).get("ok") is True
            and observation.get("passed") is True and part.get("sha256")
            and observation.get("modelSha256") == part["sha256"] and observation.get("comparisonSha256")):
        return False
    sheet = (state.get("sheets") or {}).get(cid) or {}
    records = (state.get("assembly") or {}).get("partViews")
    if not isinstance(records, list) or not sheet.get("sha256"):
        return False
    matches = [r for r in records if isinstance(r, dict) and r.get("id") == cid]
    if len(matches) != 1:
        return False
    record = matches[0]
    angles = record.get("angles")
    return (isinstance(angles, list) and all(view in angles for view in part_views.VIEWS)
            and record.get("modelSha256") == part["sha256"]
            and record.get("sheetSha256") == observation.get("sheetSha256") == sheet["sha256"]
            and record.get("comparisonSha256") == observation["comparisonSha256"])


def partition(raw, verdict, state):
    """Classify each finding independently. Missing evidence must never generate a cosmetic edit."""
    blockers, suggestions = [], []
    unverified = set()
    for issue, evidence in zip(verdict["issues"], raw["issues"], strict=True):
        if "kind" in evidence and evidence["kind"] != "other":
            issue["kind"] = evidence["kind"]
        if "priority" in evidence:
            issue["priority"] = evidence["priority"]
        if not review_decision.recorded(evidence):
            blockers.append(issue)
            continue
        cid = issue["componentId"]
        if not review_decision.optional(evidence):
            issue["remains"] = True
        suggestions.append(issue)
        if not _observed_part(state, cid):
            unverified.add(cid)
    if suggestions:
        shape_edits = raw.get("shapePatches") or {}
        for row in suggestions:
            cid = row["componentId"]
            if (row["from"] == "shape" and isinstance(shape_edits, dict) and cid in shape_edits
                    and not any(i["componentId"] == cid and i["from"] == "shape" for i in blockers)):
                raise ValueError(f"{cid}: a suggestion alone cannot authorize a shape patch")
        if (raw.get("palettePatch") and any(row["from"] == "mat" for row in suggestions)
                and not any(row["from"] == "mat" for row in blockers)):
            raise ValueError("a suggestion alone cannot authorize a finish patch")
        if not verdict["visualPass"] and not blockers and not verdict["missing"]:
            raise ValueError("a negative visualPass needs a required issue, not just minor or optional ones")
        if unverified:
            verdict["unverifiedParts"] = sorted(unverified)
        verdict.update(issues=blockers, suggestions=suggestions, accept=verdict["visualPass"])
        interface = state.get("interfaces") or {}
        verdict["accept"] = bool(approved(verdict) and interface.get("ok") is True and not interface.get("sendBacks"))


def _part_issues(verdict, cid):
    """A transform correction does not invalidate a byte-identical prototype's local visual evidence."""
    return [i for i in verdict["issues"] if i["componentId"] == cid and i["from"] != "placement"]


def validate(raw, verdict, lists, *, state=None):
    from .module_build import _reviews

    verdict["grades"] = checked_grades(raw)
    partition(raw, verdict, state or {})
    reviews = {}
    for cid in lists:
        row = raw["parts"][cid]
        if not isinstance(row, dict):
            raise ValueError(f"{cid}: give visualPass, a score and feature flags next to seen")  # noqa: TRY004
        local = _part_issues(verdict, cid)
        reviews[cid] = {**row, "issues": local}
        if not local and (not review_decision.visual(row) or "N" in str(row.get("features", "")).upper()):
            raise ValueError(f"{cid}: provide a concrete issue that is not minor for the failed visual review or missing feature")
    verdict["memberReviews"] = _reviews({"members": reviews}, lists) if lists else {}
    return verdict


def apply(state, verdict):
    """Propagate explicit per-feature verdicts, never infer acceptance from an overall score."""
    from . import module_build

    reviews = verdict.pop("memberReviews", {})
    updates = {}
    for cid in state["order"]:
        part = (state.get("built") or {}).get(cid) or {}
        if not part:
            continue
        review = reviews.get(cid) or _accepted(state, cid, part) or {}
        checks = part.get("checks") or {}
        issues = _part_issues(verdict, cid)
        if not checks.get("ok"):
            origin = "placement" if module_build.misplaced(state, cid, part) else "shape"
            for detail in checks.get("issues") or ["failed mesh inspection"]:
                verdict["issues"].append({"componentId": cid, "from": origin, "what": str(detail), "source": "moduleCheck"})
        if not reviews.get(cid) and review.get("sha256") != part.get("sha256"):
            raise ValueError(f"no matching visual evidence for {cid}")
        clean = bool(review_decision.accepted(review) and checks.get("ok") and not issues
                     and cid not in verdict["missing"] and cid not in verdict.get("unverifiedParts", ()))
        review = {**review, "accept": clean, "mode": MODE, "sha256": part["sha256"]}
        if issues:
            review["corrections"] = [{"from": x["from"], "what": x["what"]} for x in issues]
        if not clean:
            verdict["accept"] = False
        updates[cid] = {**part, "review": review}
    # A placement-only finding rejects the complete assembly even when every local review is reusable.
    verdict["accept"] = approved(verdict)
    return updates


def _measurement_files(state):
    render = (state.get("renders") or {}).get("conceptCamera")
    model = (state.get("assembly") or {}).get("glbPath")
    reference = state.get("conceptPath")
    if not (model and render and reference):
        return {}
    return {"modelSha256": Path(model), "imageSha256": Path(render).with_name("concept_lit.png"),
            "referenceSha256": Path(reference)}


def still_current(state, evidence):
    """The measured GLB, lit view and concept may not change during the review."""
    from ...store import file_digest

    files = _measurement_files(state)
    return bool(files) and all(path.is_file() and file_digest(path) == evidence.get(key)
                               for key, path in files.items())


def measured(state):
    """Compare the lit, transparent render only. White review sheets lose alpha."""
    from ... import fidelity
    from ...store import file_digest
    from . import visible_review

    files = _measurement_files(state)
    if not files or not all(p.is_file() for p in files.values()):
        return {}
    image = files["imageSha256"]
    try:
        hashes = {name: file_digest(path) for name, path in files.items()}
        result = fidelity.score_concept_view(files["referenceSha256"], image)
        evidence = {
            **hashes,
            "score": result.get("score"),
            "silhouette": (result.get("geometry") or {}).get("score"),
            "appearance": (result.get("appearance") or {}).get("score"),
            "structure": (result.get("structure") or {}).get("score"),
            "meanDeltaL": (result.get("appearance") or {}).get("meanDeltaL"),
            "weights": dict(fidelity.OVERALL_WEIGHTS),
            "reason": result.get("reason"),
        }
    except (OSError, ValueError, ArithmeticError) as exc:
        return {"score": None, "reason": type(exc).__name__}
    local = visible_review.measure(state, image)
    if local:
        evidence["local"] = local
    return evidence


def _contact_gaps(interface):
    """A gap between parts that were never required to touch isn't a defect."""
    gaps = {}
    for row in interface.get("interfaceChecks") or ():
        if (row.get("ok") is not False or not row.get("contactRequired") or not row.get("nodes")
                or row.get("gapM") is None or row.get("toleranceM") is None
                or row["gapM"] <= row["toleranceM"]):
            continue
        # A declared seat and its instance mate can describe the same seam.
        pair = frozenset(row["nodes"])
        if pair not in gaps or row["toleranceM"] < gaps[pair]["toleranceM"]:
            gaps[pair] = {k: row[k] for k in ("nodes", "gapM", "toleranceM")}
    return list(gaps.values())


def snapped(before, after):
    """Report only measured repairs of the same explicit pair, after full reinspection."""
    moves = after.get("corrections")
    if not moves or not after.get("ok") or after.get("clearanceStatus") != "ready":
        return []
    original = {frozenset(row["nodes"]): row for row in _contact_gaps(before)}
    result = []
    for row in after.get("interfaceChecks") or ():
        pair = frozenset(row.get("nodes") or ())
        if (pair in original and pair.intersection(moves) and row.get("ok") and row.get("contactRequired")
                and row.get("gapM") is not None and row["gapM"] <= row["toleranceM"]):
            previous = original[pair]
            if row["toleranceM"] == previous["toleranceM"]:
                result.append({"nodes": row["nodes"], "previousGapM": previous["gapM"], "gapM": row["gapM"],
                               "toleranceM": row["toleranceM"]})
                del original[pair]
    return result


def breakdown(state):
    """Do not present a single-view measurement as either review score or proof of completion."""
    from .assemble import FROM_VALUES

    verdict = state.get("verdict") or {}
    measured_view = verdict.get("evidence") or {}
    issues = verdict.get("issues") or []
    reported = [i for i in issues if i.get("source") != "moduleCheck" or i["from"] == "placement"]
    mesh = {i["componentId"] for i in issues if i.get("source") == "moduleCheck" and i["from"] != "placement"}
    interface = state.get("interfaces") or {}
    gaps = [*_contact_gaps(interface), *interface.get("snapped", ())]
    suggestions = list(verdict.get("suggestions") or [])
    for cid, part in (state.get("built") or {}).items():
        if not part or not part.get("sha256"):
            continue
        review = part.get("review") or {}
        ideas = list(review.get("suggestions") or []) if review.get("sha256") == part["sha256"] else []
        observed = part.get("viewReview") or {}
        if observed.get("modelSha256") == part["sha256"]:
            for row in (observed.get("views") or {}).values():
                ideas.extend(row.get("suggestions") or [])
        for idea in ideas:
            if not any(row["componentId"] == cid and row["what"] == idea["what"]
                       and row["from"] == idea["from"] for row in suggestions):
                suggestions.append({"componentId": cid, "what": idea["what"], "from": idea["from"]})
    return {
        "score": verdict.get("score"), "visualPass": verdict.get("visualPass"),
        **({"finishComparison": verdict["finishComparison"]} if verdict.get("finishComparison") else {}),
        **({"assessment": verdict["assessment"]} if "assessment" in verdict else {}),
        **({"views": verdict["assessedViews"]} if "assessedViews" in verdict else {}),
        "grades": {axis: verdict["grades"][axis] for axis in AXES if axis in (verdict.get("grades") or {})},
        "problems": {key: sum(i["from"] == key for i in reported) for key in FROM_VALUES},
        **({"suggestions": suggestions} if suggestions else {}),
        "meshFailures": len(mesh),
        **({"unverifiedParts": verdict["unverifiedParts"]} if verdict.get("unverifiedParts") else {}),
        "missing": len(verdict.get("missing") or []),
        "interfaces": False if interface.get("sendBacks") else interface.get("ok"),
        **({"contactGaps": gaps} if gaps else {}),
        "orbit": (verdict.get("mediaReview") or {}).get("decision"),
        "view": {k: measured_view[k] for k in ("score", "silhouette", "appearance", "structure", "weights", "meanDeltaL")
                 if k in measured_view},
    }


def _critical(issues):
    return any(issue.get("kind") in PROBLEMS - {"other"} or issue.get("priority") == "critical" for issue in issues)


def stalled(state):
    """Do not spend another full render and review on a lateral cosmetic change."""
    rounds = [r for r in state.get("history", ()) if r.get("node") == "highpoly" and "measured" in r]
    if len(rounds) < 2 or not state.get("reviewRound"):
        return False
    earlier, current = rounds[-2:]
    if any(type(r["measured"]) not in (float, int) for r in (earlier, current)):
        return False
    # A subjective increase alone cannot justify another broad revision
    # when reference fidelity regressed. Blocking repairs remain eligible.
    gain = current["measured"] - earlier["measured"]
    # A similar silhouette is expected when fixing materials or placement.
    # Resolving a blocker on the reviewed asset is progress even if the
    # single concept camera cannot see it. Do not infer this for old reports.
    if (gain >= -1.0 and "blockers" in current and "blockers" in earlier
            and set(map(tuple, current["blockers"])) < set(map(tuple, earlier["blockers"]))):
        return False
    return gain < 1.0


def safe_moves(state, changes):
    """Reject unsupported edits before moving a mounted assembly or detaching a large support."""
    import numpy as np

    from ...assembly_constraints import signed_gap

    components = state["components"]
    poses = {p["id"]: p for c in components.values() if c for p in c.get("placements", ())}
    after = {**poses, **{p["id"]: p for c in changes.values() for p in c["placements"]}}
    span = state["targetLength"]
    tol = span * 0.003
    for changed in changes.values():
        for p in changed["placements"]:
            old = poses[p["id"]]
            if p == old:
                continue
            for neighbour, q in poses.items():
                if neighbour == p["id"]:
                    continue
                gap = signed_gap(old, q)
                new_gap = signed_gap(p, after[neighbour])
                # AABB/OBB contact alone cannot prove real contact. Only
                # reject a clear separation or a new deep intrusion here.
                if gap <= tol and new_gap > 2 * tol:
                    return False
                if gap > tol and new_gap < -2 * tol:
                    return False
    return True


def severe(state, verdict, cid, issues):
    """What no shipped model may have: broken structure, an intersection, blocked motion, a broken map, a part that is
    not there or a mesh that fails its own checks."""
    part = (state.get("built") or {}).get(cid) or {}
    return (_critical(issues) or cid in verdict.get("missing", ()) or (part.get("checks") or {}).get("ok") is False)


def finish_access(issues):
    """A geometry finding has no authority to repaint other parts."""
    kinds = {row["from"] for row in issues}
    if kinds and kinds <= {"shape", "mat"}:
        return "local" if "mat" in kinds else "fixed"
    return None


def revision_scope(state, verdict, rows):
    """Prioritize blocking repairs and prominent fixes, retaining every unresolved finding."""
    import math

    from . import visible_review

    observations = ((verdict.get("evidence") or {}).get("local") or {}).get("members") or {}
    # Don't compare square metres to pixels if an older assembly has no
    # mapping for a member. Hidden faces can still have a blocking defect.
    registered = bool(observations) and all(cid in observations for cid in rows)
    required = {}
    elective = []
    for key, issues in rows.items():
        if severe(state, verdict, key, issues):
            required[key] = issues
            continue
        if registered:
            area = visible_review.focus(observations[key])
        else:
            places = state["components"][key].get("placements") or []
            area = sum(math.prod(sorted(p.get("sizeYUp") or (0, 0, 0))[-2:]) for p in places)
        minor = all(i.get("priority") == "minor" for i in issues)
        elective.append((minor, -area, key))
    # Count by reusable prototype, never by instance or object. Don't fan
    # out a new build to polish every minor note in an unverified layout.
    quota = max(1, min(6, math.ceil(len(state["components"]) * 0.27)))
    if stalled(state):
        return required
    selected = dict(required)
    for minor, _, cid in sorted(elective):
        if len(selected) >= quota or (minor and (selected or not (state.get("interfaces") or {}).get("ok"))):
            break
        selected[cid] = rows[cid]
    # A concrete edit on the reviewed source needs no new design session.
    # Include it in this assembly revision, before a simultaneous surface
    # transfer can obsolete the patch's GLB. The usual checks still apply.
    if not state.get("finishLocks"):
        for cid, proposal in (verdict.get("shapePatches") or {}).items():
            issues = rows.get(cid) or []
            part = (state.get("built") or {}).get(cid) or {}
            if (any(i.get("from") == "shape" and i.get("priority") == "major" for i in issues)
                    and all(i.get("from") in ("shape", "mat") and not i.get("source") for i in issues)
                    and proposal.get("shapePatch") and part.get("sha256") and part.get("constructionSha256")
                    and proposal.get("modelSha256") == part["sha256"]
                    and proposal.get("shapeSourceSha256") == part["constructionSha256"]):
                selected[cid] = issues
    return selected


def _technical_rank(entry):
    """A visual gain cannot replace an intact assembly with a broken one."""
    report = entry.get("interfaces") or {}
    built = entry.get("built") or {}
    broken = sum(not (p.get("checks") or {}).get("ok") for p in built.values() if p)
    detached = bool(report.get("clearanceGroups") and len(report["clearanceGroups"]) > 1)
    # Only verified physical failures count before an aesthetic tie-break.
    # One pair can be reported for both sides of a mount. Other diagnostics
    # (including old checkpoints lacking witnesses) remain the last tie-break.
    confirmed = {
        tuple(sorted(row["nodes"]))
        for row in report.get("sendBacks") or []
        if len(row.get("nodes") or []) == 2 and row.get("measured")
    }
    ready = report.get("clearanceStatus") == "ready"
    return (
        report.get("ok") is True,
        not detached,
        -broken,
        ready,
        -len(confirmed) if ready else 0,
    )


def prefer(candidate, previous):
    """A directly observed regression cannot be outweighed by noisy absolute grades."""
    verdict, earlier = candidate["verdict"], previous["verdict"]
    if set(verdict.get("missing") or ()) - set(earlier.get("missing") or ()):
        # A part removed from the model can also make a measured collision disappear.
        return False
    now, before = (v.get("assessment") or {} for v in (verdict, earlier))
    lost_request = ("brief" in before and before["brief"]["status"] == "met"
                    and ("brief" not in now or now["brief"]["status"] != "met"))
    if concerns(verdict) or lost_request:
        return _technical_rank(candidate) > _technical_rank(previous)
    return rank(candidate) > rank(previous)


def rank(entry):
    verdict = entry.get("verdict") or {}
    measured = (verdict.get("evidence") or {}).get("score")
    return (
        *_technical_rank(entry),
        -sum(_critical([issue]) for issue in verdict.get("issues") or []),
        verdict.get("accept") is True,
        measured is not None,
        10 * entry["score"] + (measured or 0.0),
        -len((entry.get("interfaces") or {}).get("sendBacks") or []),
    )
