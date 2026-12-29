"""Recompile technical failures from a verified, versioned construction without redesigning the part."""

from __future__ import annotations

from hashlib import sha256

import numpy as np

from ... import solid_surfaces
from ...i18n import tr
from ...store import Problem
from . import inspection, module_lods, plan


# The version introducing a revised Boolean subdivision. Later compiler changes must not
# silently alter what this particular repair does to an existing construction.
_SUBDIVISION = 18
_UV_PRECISION = 19
_CUT_INTERSECTIONS = 20
_CUT_DIAGONAL = 21


def _tiled_check(checks):
    """A failed atlas test alone is not evidence that a repeating surface needs a UV offset."""
    metrics = (checks.get("metrics") or {}).get("uv") or {}
    failures = checks.get("failedMetrics")
    total, verified = metrics.get("textureSetCount"), metrics.get("verifiedTiledSets")
    return (bool(failures) and all(stage == "uv" and field in {"no_overlap", "island_padding", "packing_efficiency"}
                                   for stage, field in failures)
            and type(verified) is int and type(total) is int and 0 <= verified < total
            and metrics.get("bakeAtlases") == [] and metrics.get("totalFaces")
            and metrics.get("mappedFaces") == metrics["totalFaces"])


def _technical(part):
    from . import module_build

    checks = part.get("checks") or {}
    return (part.get("backend") == "procedural" and not part.get("accepted") and checks.get("ok") is False
            and part.get("sha256") and part.get("constructionSha256")
            and checks.get("source") == module_build._check_source(part)
            and (any(pair[0] == "topology" for pair in checks.get("failedMetrics") or []) or _tiled_check(checks)))


def _upgrade(recipe, checks):
    version = recipe.get("constructionVersion")
    if recipe.get("purpose") != "highpoly" or type(version) is not int or "geometrySha256" in recipe:
        return None
    if version == _SUBDIVISION - 1 and any(pair[0] == "topology" for pair in checks["failedMetrics"]):
        return _SUBDIVISION
    if version == _UV_PRECISION - 1 and _tiled_check(checks):
        return _UV_PRECISION
    if version == _CUT_INTERSECTIONS - 1 and ["topology", "degenerate_faces"] in checks["failedMetrics"]:
        target = _CUT_INTERSECTIONS
    elif version == _CUT_DIAGONAL - 1 and ["topology", "duplicate_faces"] in checks["failedMetrics"]:
        target = _CUT_DIAGONAL
    else:
        return None
    # Do not offer an archived upgrade just because a version is older.
    # A real cut must change, with all material assignments still in use
    # and the fitted bounds of every shell preserved. Normal QA follows.
    try:
        old = module_lods.detail_shells(recipe)
        new = module_lods.detail_shells({**recipe, "constructionVersion": target})
    except (ArithmeticError, ValueError) as exc:
        raise Problem(422, str(exc), code="WORKFLOW_BAD_SELECTION") from exc
    if (len(old) == len(new) and any(len(a.faces) > len(b.faces) for a, b in zip(old, new))
            and all(a.source == b.source and set(a.finishes) == set(b.finishes)
                    and np.array_equal(a.points.min(axis=0), b.points.min(axis=0))
                    and np.array_equal(a.points.max(axis=0), b.points.max(axis=0)) for a, b in zip(old, new))):
        return target
    return None


def available(state):
    if state.get("inputKind") == "edit" or not state.get("modulePlan") or not plan.grouped(state):
        return {}
    result = {}
    for cid in state.get("order", ()):
        part = (state.get("built") or {}).get(cid)
        if part and _technical(part) and _upgrade(inspection.read_recipe(cid, part, with_model=True), part["checks"]):
            result[cid] = part["sha256"]
    return result


def request(state, decision, notes):
    from .. import gates

    form = decision["formValues"]
    scope = form["repairMesh"]
    if (set(form) != {"repairMesh"} or not isinstance(scope, dict) or not scope or notes
            or decision.get("selectedParts") or decision.get("viewportSnips") or gates.in_words(decision)
            or available(state) != scope):
        raise Problem(422, tr("任务参数无效"), code="WORKFLOW_BAD_SELECTION")
    chosen = [cid for cid in state["order"] if cid in scope]
    findings, comparisons = {}, {}
    verdict = state.get("verdict") or {}
    for cid in chosen:
        # Technical failures were measured on the old file. A later visual objection, even on
        # an identical board, is new evidence and must reach the independent reviewer.
        observations = [row["what"] for row in verdict.get("issues", ())
                        if row["componentId"] == cid and row.get("source") != "moduleCheck"]
        if observations:
            findings[cid] = observations
            continue
        part = state["built"][cid]
        report = part.get("viewReview") or {}
        if (report.get("passed") is not True or not report.get("inspectionInput")
                or cid in (verdict.get("missing") or ()) or not _tiled_check(part["checks"])
                or (report.get("featureProof") or {}).get("shots")):
            continue
        source = inspection.read_recipe(cid, part, with_model=True)
        if _upgrade(source, part["checks"]) == _UV_PRECISION:
            comparisons[cid] = {k: part[k] for k in ("glbPath", "sha256", "viewReview")}
            # These observations belonged to the accepted inspection. Keep them separate
            # from new objections, which require a fresh decision even on identical pixels.
            if prior := (state.get("assemblyFindings") or {}).get(cid):
                comparisons[cid]["priorFindings"] = prior
    return {"rebuild": chosen, "buildFrom": "mesh", "buildFromByPart": {cid: "mesh" for cid in chosen},
            "reviewRound": int(state.get("reviewRound") or 0) + 1, "buildFeedback": {}, "assemblyFindings": findings,
            "meshComparisons": comparisons,
            "circled": [], "orbitReview": {}, "repaint": {}, "finishTransfers": {}, "reviewRevisions": True,
            "history": [{"node": "highpoly", "decision": "revise", "rebuild": chosen, "meshRepair": scope,
                         "channel": decision.get("sourceChannel")}]}


def recipes(state, active):
    """Reproduce the old GLB byte for byte before switching its affected compiler pass."""
    targets = {}
    for cid in active:
        row = state["members"][cid]
        if row.get("start") != "mesh":
            continue
        part = row.get("previous") or {}
        reason = tr("无法核对部件 {id} 的材质和建模记录，请重新生成该部件", id=cid)
        if (not _technical(part) or not row.get("assemblyRevision") or row.get("request")
                or state.get("corrections") or state.get("repaint") or row.get("finishTransfer")
                or state.get("circled") or row.get("orbitPictures")):
            raise Problem(422, reason, code="WORKFLOW_BAD_SELECTION")
        recipe, used = inspection.finish_recipe(cid, part)
        version = _upgrade(recipe, part["checks"])
        if version is None:
            raise Problem(422, reason, code="WORKFLOW_BAD_SELECTION")
        palette = solid_surfaces.validate_palette(state["design"]["palette"])
        original = solid_surfaces.validate_palette(recipe["palette"])
        if any(palette.get(key) != original[key] for key in used):
            raise Problem(422, reason, code="WORKFLOW_BAD_SELECTION")
        before = module_lods.detail_shells(recipe)
        raw = solid_surfaces.export_glb(before, recipe["palette"], stage="maps",
                                       texels_per_metre=recipe["density"], tile_size=recipe["tileSize"])
        if sha256(raw).hexdigest() != part["sha256"]:
            raise Problem(422, reason, code="WORKFLOW_BAD_SELECTION")
        target = {**recipe, "constructionVersion": version}
        if version == _UV_PRECISION and not solid_surfaces.precision_repair(
                before, module_lods.detail_shells(target), recipe["tileSize"] / recipe["density"]):
            raise Problem(422, reason, code="WORKFLOW_BAD_SELECTION")
        targets[cid] = target
    return targets
