"""One independent visual assessment with per-prototype evidence.

A successful programmatic check is not a visual acceptance. The worker
sends actual isolated views; the reviewer sees the assembly and the views
together. Revisiting a failed area does not re-run the other workers.
"""

from __future__ import annotations

import json
from pathlib import Path

from ...i18n import current_locale
from ...store import file_digest
from . import surface

MODE = "assembly-v1"
AXES = ("silhouette", "spatial", "geometry", "materials", "lighting")
PROBLEMS = {"opening", "penetration", "motion", "texture", "other"}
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


def requested(state, files):
    """Reuse a review only for an accepted, byte-identical unchanged prototype."""
    lists = {}
    assignments = {}
    comparisons = {}
    sheets = {}
    for cid in state.get("order", []):
        part = (state.get("built") or {}).get(cid) or {}
        if not part.get("sha256"):
            continue
        review = part.get("review") or {}
        if (
            review.get("accept")
            and review.get("mode") == MODE
            and review.get("sha256") == part["sha256"]
            and part.get("checks", {}).get("ok")
        ):
            continue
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
    instruction = f"""
Unit views (first angle, opposite, front, side) show one module alone, with repeated mechanisms ONCE. They tell missing geometry
from hidden geometry. There are no neighbours and no lighting in these diffuse views.
When a comparison is attached instead, each row starts with that part's drawing and the current GLB in studio light.
Remaining columns are diagnostics. The drawing can share errors with its model. Assess the full assembly against
the original concept and brief. The isolated render shows which visible surfaces belong to this part.
For each id listed below include "features" (one Y, N or ? per check, in order) and "score" (0-10, how close the part is to the
concept) inside its parts entry beside "seen" and "note". A deficient part needs an issue explaining the discrepancy.
? is for what is hidden. Every N needs an issue that says what is wrong.
"kind" of an issue is "opening" for a hole through surfaces that should be closed, "penetration" for visible
intersections, "motion" for obstructed travel, "texture" for missing or broken maps, and "other" for everything else.
"from" is "mat" when the surface that is there needs another finish or another value of a shared one (name the finish and the
layer), and "shape" when geometry is added or changed, also for a feature that glows.
One issue for each member and cause, with the dimensions or features it is about: whoever changes the member reads only this.
"priority" is "critical" for broken structure or motion, "major" for a difference that is seen when the whole
model is seen, or "minor" for one that is seen only from close up. Give exactly flagCount answers per requested part.
Both top-level fields are required: "score" (whole model, 0..10) and "grades" (five independent 0..10 judgments of how close the
model is to the concept, with keys silhouette, spatial, geometry, materials, lighting).
The separate single-camera measurement is not a model quality grade.
Feature checks per prototype (in order):
""" + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    palette = (state.get("modulePlan") or {}).get("palette")
    if palette:
        instruction += (
            "\nShared finishes [sRGB, roughness, metallic, surface controls, emission, coverage, variation]."
            " A material correction names the finish that is there, or the one that replaces it. "
            + json.dumps(palette, separators=(",", ":"))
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
    existing = {i.get("componentId") for i in raw.get("issues", []) if isinstance(i, dict)}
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
        if cid not in existing and ("N" in text or ("score" not in fields and row["score"] < surface.REVIEW_GATE)):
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
    if not problems and not axes and not shape_missing:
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
    if shape_missing:
        request += 'Include top-level "score" for how close the whole model is to the concept, a number from 0 to 10. '
    if axes:
        request += 'Include top-level "grades" with 0..10 scores only for these keys: ' + ", ".join(axes) + ". "
    if problems:
        request += (
            "Use this form for incomplete member observations: "
            '{"repair":{"member_id":{"features":"YN?","issue":{"what":"reason","from":"shape"}}}}. '
            "Provide only the requested fields. Integer seen is the observed count. Score is 0..10. "
            "Give exactly flagCount Y/N/? characters in order. A missing feature or low score without an "
            "existing issue needs an issue with from=shape, mat or placement. Preserve valid observations. "
            + json.dumps(problems, ensure_ascii=False, separators=(",", ":"))
        )
    missing = [*problems, *axes] + (["score"] if shape_missing else [])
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
                     "finishes": list(recipe["palette"])}
        sources[cid] = {"solids": recipe["solids"], "sha256": part["constructionSha256"],
                        "modelSha256": part["sha256"]}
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
    from . import part_views

    patches = raw.get("shapePatches", {})
    if not isinstance(patches, dict) or not patches.keys() <= sources.keys():
        raise ValueError("shapePatches must be keyed by an id in assembly_geometry.json.")
    proposals = {}
    for cid, patch in patches.items():
        changes = [i for i in verdict["issues"] if i["componentId"] == cid]
        if not changes or any(i["from"] != "shape" for i in changes) or cid in verdict["missing"]:
            raise ValueError(f"{cid}: shapePatches requires only shape issues on an existing part.")
        proposals[cid] = {**part_views.checked_shape_patch(patch, sources[cid]),
                          "modelSha256": sources[cid]["modelSha256"]}
    return proposals


def validate(raw, verdict, lists):
    from .module_build import _reviews

    verdict["grades"] = checked_grades(raw)
    for issue, evidence in zip(verdict["issues"], raw.get("issues") or [], strict=True):
        kind = evidence.get("kind", "other")
        if not isinstance(kind, str) or kind not in PROBLEMS:
            raise ValueError("invalid issue kind")
        if kind != "other":
            issue["kind"] = kind
        if evidence.get("priority") in ("critical", "major", "minor"):
            issue["priority"] = evidence["priority"]
    reviews = {}
    for cid in lists:
        row = raw["parts"][cid]
        if not isinstance(row, dict):
            raise ValueError(f"{cid}: give a score and feature flags next to seen")  # noqa: TRY004 - `ai.ask` sends a ValueError back
        local = [i for i in verdict["issues"] if i["componentId"] == cid]
        reviews[cid] = {**row, "issues": local}
        if not local:
            # A concrete defect may not disappear because the agent omitted
            # its issue entry. A failing score also needs a useful reason.
            score = row.get("score")
            if (
                type(score) not in (float, int)
                or "N" in str(row.get("features", "")).upper()
                or score < surface.REVIEW_GATE
            ):
                raise ValueError(f"{cid}: provide a concrete issue for the failing score or missing feature")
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
        review = reviews.get(cid) or part.get("review") or {}
        checks = part.get("checks") or {}
        issues = [x for x in verdict["issues"] if x["componentId"] == cid]
        if not checks.get("ok"):
            origin = "placement" if module_build.misplaced(state, cid, part) else "shape"
            for detail in checks.get("issues") or ["failed mesh inspection"]:
                verdict["issues"].append({"componentId": cid, "from": origin, "what": str(detail), "source": "moduleCheck"})
        if not reviews.get(cid) and review.get("sha256") != part.get("sha256"):
            raise ValueError(f"no matching visual evidence for {cid}")
        clean = bool(review.get("accept") and checks.get("ok") and not issues and cid not in verdict["missing"])
        review = {**review, "accept": clean, "mode": MODE, "sha256": part["sha256"]}
        if issues:
            review["corrections"] = [{"from": x["from"], "what": x["what"]} for x in issues]
        if not clean:
            verdict["accept"] = False
        updates[cid] = {**part, "review": review}
    return updates


def measured(state):
    """Compare the lit, transparent render only. White review sheets lose alpha."""
    from ... import fidelity
    from ...store import file_digest
    from . import visible_review

    render = (state.get("renders") or {}).get("conceptCamera")
    model = (state.get("assembly") or {}).get("glbPath")
    reference = state.get("conceptPath")
    if not (model and render and reference):
        return {}
    image = Path(render).with_name("concept_lit.png")
    if not all(p.is_file() for p in (image, Path(model), Path(reference))):
        return {}
    try:
        result = fidelity.score_concept_view(reference, image)
        evidence = {
            "modelSha256": file_digest(Path(model)),
            "imageSha256": file_digest(image),
            "referenceSha256": file_digest(Path(reference)),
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


def breakdown(state):
    """Do not present a single-view measurement as either review score or proof of completion."""
    from .assemble import SCORE_GATE, FROM_VALUES

    verdict = state.get("verdict") or {}
    measured_view = verdict.get("evidence") or {}
    issues = verdict.get("issues") or []
    reported = [i for i in issues if i.get("source") != "moduleCheck" or i["from"] == "placement"]
    mesh = {i["componentId"] for i in issues if i.get("source") == "moduleCheck" and i["from"] != "placement"}
    interface = state.get("interfaces") or {}
    return {
        "score": verdict.get("score"), "threshold": SCORE_GATE,
        **({"finishComparison": verdict["finishComparison"]} if verdict.get("finishComparison") else {}),
        **({"assessment": verdict["assessment"]} if "assessment" in verdict else {}),
        **({"views": verdict["assessedViews"]} if "assessedViews" in verdict else {}),
        "grades": {axis: verdict["grades"][axis] for axis in AXES if axis in (verdict.get("grades") or {})},
        "problems": {key: sum(i["from"] == key for i in reported) for key in FROM_VALUES},
        "meshFailures": len(mesh),
        "missing": len(verdict.get("missing") or []),
        "interfaces": False if interface.get("sendBacks") else interface.get("ok"),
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
    return gain < -1.0 or (gain < 1.0 and current.get("score", 0) - earlier.get("score", 0) < 0.3)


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
        part = (state.get("built") or {}).get(key) or {}
        if (
            _critical(issues)
            or key in verdict.get("missing", [])
            or (part.get("checks") or {}).get("ok") is False
        ):
            required[key] = issues
            continue
        if registered:
            area = visible_review.focus(observations[key])
        else:
            places = state["components"][key].get("placements") or []
            area = sum(math.prod(sorted(p.get("sizeYUp") or (0, 0, 0))[-2:]) for p in places)
        review = part.get("review") or {}
        minor = all(i.get("priority") == "minor" for i in issues)
        impact = math.sqrt(area) * (11.0 - float(review.get("score", 7.0)))
        elective.append((minor, -impact, key))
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
