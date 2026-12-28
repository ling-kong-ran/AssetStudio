"""A technical rework can change only the measured UV seams of a replayable, visually reviewed draft."""
from __future__ import annotations

import hashlib
from dataclasses import fields

import numpy as np

from ... import solid_surfaces
from ...i18n import tr
from . import assembly_review, inspection, module_lods, part_views, plan, surface

# Version 16 joins independent smooth wall charts. Version 17 also unfolds changing cross sections.
# Previously issued v16 repairs stay byte-replayable even after the compiler advances.
CHART_VERSION = 17


def _technical_issue(part):
    from . import module_build

    checks = part.get("checks") or {}
    faults = checks.get("faults") or []
    return not (part.get("backend") != "procedural" or part.get("accepted")
            or any(item.get("accepted") for item in (part.get("checkHistory") or []))
            or not part.get("sha256") or not part.get("constructionSha256")
            or checks.get("source") != module_build._check_source(part)
            or checks.get("ok") is not False or checks.get("failedMetrics") != [["uv", "seam_placement"]]
            or len(checks.get("issues") or []) != 1 or len(faults) != 1 or faults[0].get("id") != "module"
            or checks.get("dryRunContacts", {}).get("ok", True) is not True)


def _only_seams(part, component):
    review = part.get("review") or {}
    if (not _technical_issue(part) or review.get("pending")
            or review.get("mode") != assembly_review.MODE or review.get("sha256") != part["sha256"]
            or review.get("accept") is not False or review.get("issues") or review.get("corrections")
            or type(review.get("score")) not in (int, float) or review["score"] < surface.REVIEW_GATE):
        return False
    expected = surface._checklist({"component": component})
    observed = review.get("checklist") or []
    return (len(observed) == len(expected)
            and all(row.get("present") == "yes" and all(row.get(k) == value for k, value in item.items())
                    for row, item in zip(observed, expected)))


def requested(state, verdict, cid):
    """The approval decision supplies the scope. Never infer a repair from the wording of a finding."""
    if (not state.get("modulePlan") or state.get("inputKind") == "edit" or cid in verdict.get("missing", [])
            or (verdict.get("mediaReview") or {}).get("decision") in ("unavailable", "revise")):
        return False
    issues = [i for i in verdict["issues"] if i["componentId"] == cid]
    if len(issues) != 1 or issues[0].get("source") != "moduleCheck" or issues[0].get("from") != "shape":
        return False
    part = (state.get("built") or {}).get(cid) or {}
    if not _only_seams(part, state["components"][cid]) or not plan.grouped(state):
        return False
    sheet = part_views.checked_sheet(state, cid)
    if not part_views.trusted(cid, sheet, part):
        return False
    recipe = inspection.read_recipe(cid, part, with_model=True)
    return (recipe.get("purpose") == "highpoly" and "geometrySha256" not in recipe
            and type(recipe.get("constructionVersion")) is int and 1 <= recipe["constructionVersion"] < CHART_VERSION)


def _same_geometry(a, b):
    """Include every authored datum, including frame and material assignment, except UVs."""
    return (len(a) == len(b) and all(np.array_equal(getattr(x, field.name), getattr(y, field.name))
                                     for x, y in zip(a, b) for field in fields(x) if field.name != "charts"))


def _replay(ctx, state, cid, row):
    part = row["previous"]
    if (not row.get("assemblyRevision") or state.get("circled") or row.get("orbitPictures") or row.get("circled")
            or not _only_seams(part, row["component"]) or not part_views.trusted(cid, row["sheet"], part)):
        return None
    candidate = _measured(ctx, state, cid, row, part, state["design"]["palette"])
    return candidate[:2] if candidate else None


def _measured(ctx, state, cid, row, part, palette):
    from . import module_build

    raw = inspection.read_recipe(cid, part, with_model=True)
    version = raw.get("constructionVersion")
    if (raw.get("purpose") != "highpoly"
            or set(raw) - {"purpose", "constructionVersion", "solids", "palette", "size", "density", "tileSize"}
            or type(version) is not int or not 1 <= version < CHART_VERSION):
        return None
    before = module_lods.detail_shells(raw)
    original = solid_surfaces.validate_palette(raw["palette"])
    shared = solid_surfaces.validate_palette(palette)
    if any(original[slot] != shared.get(slot) for shell in before for slot in shell.finishes):
        return None
    payload = solid_surfaces.export_glb(before, raw["palette"], stage="maps",
                                       texels_per_metre=raw["density"], tile_size=raw.get("tileSize", 256))
    if hashlib.sha256(payload).hexdigest() != part["sha256"]:
        return None
    del payload
    ctx.check_cancelled()
    target = 16 if version < 16 else CHART_VERSION
    recipe = {**raw, "constructionVersion": target}
    after = module_lods.detail_shells(recipe)
    if not _same_geometry(before, after) or not any(not np.array_equal(x.charts, y.charts) for x, y in zip(before, after)):
        return None
    del before, after
    # Measure the new candidate before committing a worker to UV-only repair. The normal graph repeats
    # production checks, contacts, four-view renders and assembly review on the actual delivered bytes.
    temp = {**state, "corrections": {cid: part["checks"]["issues"]}, "round": 1}
    shape = module_build._compile_stage(temp, "shape", {cid: recipe})
    draft = module_build._compile_stage({**temp, **shape}, "maps")["drafts"][cid]
    report = module_build._check_member(cid, draft, row, state["platform"], asset_type=plan.asset_type_of(state))
    if not report["ok"] or draft["sha256"] == part["sha256"]:
        return None
    inspection.read_recipe(cid, part, with_model=True)
    evidence = {"sourceSha256": part["sha256"], "sourceConstructionSha256": part["constructionSha256"],
                "fromVersion": version, "version": target, "candidateSha256": draft["sha256"]}
    contacts = part["checks"].get("dryRunContacts")
    if contacts is not None:
        report = module_build.with_contacts(report, contacts["conflicts"], contacts["checkedSiblings"])
    return recipe, evidence, {**draft, "uvRepair": evidence, "checks": report}


def pending(ctx, state, built, conflicts):
    """Offer a measured UV-only operation separately from the finish-only job it follows.

    Only exact procedural drafts with verified, repeatable tile sources are reproducible. A prior
    human choice, an edit, a different chart source or any other failed metric blocks this path.
    """
    if (not plan.grouped(state) or state.get("inputKind") == "edit" or plan._asked_for(state)
            or state.get("repaint") or state.get("finishLocks") or state.get("circled")):
        return {}
    options = {}
    for cid, part in built.items():
        if ((state.get("buildFromByPart") or {}).get(cid) != "mat" or not _technical_issue(part)
                or part.get("review") != {"mode": assembly_review.MODE, "pending": True} or part.get("viewReview")):
            continue
        prior = (state.get("built") or {}).get(cid) or {}
        if not _technical_issue(prior) or (prior.get("viewReview") or {}).get("passed") is not False:
            continue
        uv = part["checks"].get("metrics", {}).get("uv") or {}
        if (not uv.get("verifiedTiledSets") or uv["verifiedTiledSets"] != uv.get("textureSetCount")
                or uv.get("bakeAtlases") or not set(_METRICS) <= uv.keys()):
            continue
        recipe, used = inspection.finish_recipe(cid, part)
        if used.intersection(conflicts):
            # A different shared surface would invalidate the measurements of this candidate.
            continue
        original = inspection.read_recipe(cid, prior, with_model=True)
        if ({k: v for k, v in original.items() if k != "palette"}
                != {k: v for k, v in recipe.items() if k != "palette"}):
            continue
        row = {"component": state["components"][cid], "contract": plan._part_contracts(state).get(cid)}
        session = {"members": {cid: row}, "assetType": plan.asset_type_of(state), "platform": state.get("platform") or "pc"}
        if measured := _measured(ctx, session, cid, row, part, recipe["palette"]):
            draft = measured[2]
            after = draft["checks"]["metrics"]["uv"]
            if (draft["checks"]["ok"] and after["flatVisibleSeamPct"] < uv["flatVisibleSeamPct"]
                    and all(after[key] <= uv[key] for key in _METRICS)):
                options[cid] = draft
    return options


_METRICS = ("flatVisibleSeamPct", "p95AngleRatio", "p95AreaRatio", "texelDensityRatio")


def information(part, alternate):
    return {**alternate["uvRepair"], **{label: {key: row["checks"]["metrics"]["uv"][key] for key in _METRICS}
            for label, row in [("current", part), ("candidate", alternate)]}}


def candidates(ctx, state, active):
    recipes, evidence = {}, {}
    if state.get("round") or state.get("corrections") or state.get("repaint"):
        return recipes, evidence
    for cid in active:
        row = state["members"][cid]
        if row.get("start") != "uv":
            continue
        ctx.check_cancelled()
        try:
            candidate = _replay(ctx, state, cid, row)
        except (ValueError, ArithmeticError):
            # A historical operator which can no longer yield the same surfaces is not an exact replay.
            candidate = None
        if candidate is None:
            ctx.log(tr("部件 {id} 无法仅修复 UV。原稿已保留，将按退回意见重新建模。", id=cid))
            continue
        recipes[cid], evidence[cid] = candidate
        ctx.log(tr("部件 {id} 仅重排 UV，将重新检查几何、材质和各个视角。", id=cid))
    return recipes, evidence
