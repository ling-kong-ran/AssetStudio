"""One independent visual assessment with per-prototype evidence.

A successful programmatic check is not a visual acceptance. The worker
sends actual isolated views; the reviewer sees the assembly and the views
together. Revisiting a failed area does not re-run the other workers.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import surface

MODE = "assembly-v1"
AXES = ("silhouette", "spatial", "geometry", "materials", "lighting")
PROBLEMS = {"opening", "penetration", "motion", "texture", "other"}


def queue(state):
    """Repair broken output once. Defer all aesthetic decisions to the whole-model review."""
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
    sheets = {}
    for cid in state.get("order", []):
        part = (state.get("built") or {}).get(cid) or {}
        if part.get("failed") or not part.get("sha256"):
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
        path = part.get("renders", {}).get("sheet")
        if path and Path(path).is_file():
            name = sheets.setdefault(path, f"unit_{len(sheets) + 1}.png")
            files[name] = Path(path)
            assignments[cid] = name
    data = {
        k: {"view": assignments.get(k), "flagCount": len(rows), "checks": [x["text"] for x in rows]}
        for k, rows in lists.items()
    }
    instruction = """
You are the independent final visual reviewer. Unit views (first angle, opposite, front, side) isolate
one module, including repeated mechanisms ONCE. Use these attachments to distinguish missing geometry
from occlusion in the whole. Do not expect neighbours or lighting in these isolated diffuse views.
For each id listed below include "features" (one Y, N or ? per check, in order) and "score" (0-10)
inside its parts entry beside "seen" and "note". E.g. {"seen":2,"note":"...","features":"YYN?","score":7}.
Use ? only for occlusion. Every N needs a matching issue. Report real holes through supports, floating
structures, unintended overlaps, interference or missing materials in issues. Distinguish intended openings.
Set "kind" to "opening" only for an unintended THROUGH gap between surfaces, "penetration" for visible
intersections, "motion" for obstructed travel, "texture" for missing or broken maps. Use "other" for
recess depth, trim, styling, material variation, roughness, translucency and colour or lighting differences.
Still report these as real discrepancies, with the affected finish key or layer when evident.
Use "mat" for reassignment of existing surfaces to the shared finishes. If a lip, strip, recess or
other physical feature must be added or reshaped, use "shape" even for emissive trims.
State a short local fix, with affected dimensions or features. Keep unaffected shapes intact.
Do not invent a defect to fill a note. Give honest counts and grade all criteria. Prioritize visible
reference differences, not optional inventions. Combine related defects on one member in one actionable
issue. Give "priority" as "critical" for broken structure or motion, "major" for a visible discrepancy
or "minor" for close-up polish. Return exactly flagCount explicit answers per requested part.
Both top-level fields are required: "score" (whole-model shape quality, 0..10) and "grades"
(five independent 0..10 judgments with keys silhouette, spatial, geometry, materials, lighting).
The application computes a separate 100-point delivery score. Reserve 9+ for close agreement.
Feature checks per prototype (in order):
""" + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    palette = (state.get("modulePlan") or {}).get("palette")
    if palette:
        instruction += (
            "\nShared finishes [sRGB, roughness, metallic, surface controls, emission, coverage, variation]."
            " Name the existing or replacement finish in a material correction. "
            + json.dumps(palette, separators=(",", ":"))
        )
    return lists, instruction


def repair_fields(raw, lists, validate_full):
    """Keep accepted fields intact. Ask only for absent or malformed evidence.

    No inferred Y or missing-item padding. A new negative finding must be
    explained and is additive to the original reviewer findings.
    """
    from .agent_step import RepairAnswer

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
                raise ValueError("give a numeric shape score from 0 to 10")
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
        request += 'Include top-level "score" for whole-model shape quality, a number from 0 to 10. '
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
    raise RepairAnswer("incomplete review fields: " + ", ".join(missing), request, restore)


def validate(raw, verdict, lists):
    from .module_build import _reviews

    grades = raw.get("grades")
    if (
        not isinstance(grades, dict)
        or set(grades) != set(AXES)
        or any(type(x) not in (int, float) or not 0 <= x <= 10 for x in grades.values())
    ):
        raise ValueError("grade each axis: " + ", ".join(AXES) + " with numbers from 0 to 10")
    verdict["grades"] = grades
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
            raise ValueError(f"{cid}: give a score and feature flags next to seen")  # noqa: TRY004 - ask_json retries ValueError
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
    reviews = verdict.pop("memberReviews", {})
    updates = {}
    for cid in state["order"]:
        part = (state.get("built") or {}).get(cid) or {}
        if not part or part.get("failed"):
            continue
        review = reviews.get(cid) or part.get("review") or {}
        checks = part.get("checks") or {}
        issues = [x for x in verdict["issues"] if x["componentId"] == cid]
        if not checks.get("ok"):
            for detail in checks.get("issues") or ["failed mesh inspection"]:
                verdict["issues"].append({"componentId": cid, "from": "shape", "what": str(detail)[:300]})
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
            "reason": result.get("reason"),
        }
    except (OSError, ValueError, ArithmeticError) as exc:
        return {"score": None, "reason": type(exc).__name__}
    local = visible_review.measure(state, image)
    if local:
        evidence["local"] = local
    return evidence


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
            delta = np.linalg.norm(np.subtract(p["centerYUp"], old["centerYUp"]))
            if delta > span * 0.06:
                return False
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
            or part.get("failed")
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


def rank(entry):
    """A visual gain cannot replace an intact assembly with a broken one."""
    report = entry.get("interfaces") or {}
    built = entry.get("built") or {}
    broken = sum(not (p.get("checks") or {}).get("ok") for p in built.values() if p)
    missing = len((entry.get("assembly") or {}).get("missing") or [])
    verdict = entry.get("verdict") or {}
    critical = sum(_critical([issue]) for issue in verdict.get("issues") or [])
    detached = bool(report.get("clearanceGroups") and len(report["clearanceGroups"]) > 1)
    measured = (verdict.get("evidence") or {}).get("score")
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
        -missing,
        report.get("ok") is True,
        not detached,
        -broken,
        ready,
        -len(confirmed) if ready else 0,
        -critical,
        verdict.get("accept") is True,
        measured is not None,
        10 * entry["score"] + (measured or 0.0),
        -len(report.get("sendBacks") or []),
    )
