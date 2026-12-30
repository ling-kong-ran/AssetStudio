"""A reproducible quality breakdown. Unobserved work receives no grade."""

from __future__ import annotations

import math
from pathlib import Path

from ...store import Problem, file_digest
from . import assembly_review, master_source

WEIGHTS = {
    "silhouette": 20,
    "spatial": 15,
    "geometry": 20,
    "materials": 15,
    "lighting": 10,
    "topology": 10,
    "game": 10,
}
GAME = ("scale_pivots", "joints", "collision", "lod", "export_roundtrip")
TECHNICAL = ("topology", "uv", "textures")


def _number(x, maximum):
    return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= maximum


def _integrity(master):
    keys = ("engineering", "exchange", "recipe")
    if (
        not master.get("sha256")
        or not master.get("path")
        or not all(master.get(key + "Path") and master.get(key + "Sha256") for key in keys)
    ):
        return False
    try:
        master_source.check_master(master)
    except (OSError, KeyError, ValueError, TypeError, Problem):
        return False
    return True


def _bound(state, master, evidence, visual):
    """Both render measurements and the two geometry files must identify the same design."""
    low = state.get("low") or {}
    package = state.get("package") or {}
    delivered = package.get("sha256")
    qa = state.get("qa") or {}
    if not (
        master.get("sha256")
        and evidence.get("modelSha256") == master["sha256"]
        and low.get("masterSha256") == master["sha256"]
        and delivered
        and qa.get("modelSha256") == visual.get("modelSha256") == delivered
        and (state.get("baked") or {}).get("sha256") == delivered
        and _number(evidence.get("score"), 100)
        and _number(visual.get("score"), 100)
    ):
        return False
    try:
        files = package.get("files") or {}
        if not files:
            return False
        checked = {}

        def digest(name):
            if name not in checked:
                checked[name] = file_digest(Path(name))
            return checked[name]

        for row in files.values():
            if "lodSha256" in qa:
                levels = row.get("lods") or []
                if (len(levels) != 3 or levels[0] != row["lod0"]
                        or [digest(p) for p in levels] != qa["lodSha256"]
                        or qa["lodSha256"][0] != delivered):
                    return False
            elif digest(row["lod0"]) != delivered:
                return False
        if any(
            row.get("fbxSha256") and file_digest(Path(row["fbx"])) != row["fbxSha256"] for row in files.values()
        ):
            return False
        reference = file_digest(Path(state["conceptPath"]))
        if not (reference == evidence.get("referenceSha256") == visual.get("referenceSha256")):
            return False
        frame = Path(state["renders"]["conceptCamera"]).with_name("concept_lit.png")
        return file_digest(frame) == evidence.get("imageSha256") and file_digest(
            Path(visual["frame"])
        ) == visual.get("imageSha256")
    except (OSError, KeyError, ValueError, TypeError):
        return False


def _observed(checks, key):
    row = checks.get(key) or {}
    status = row.get("status")
    return status in ("passed", "failed")


def _topology(checks, baked):
    """Two points per measured requirement, plus two each for coverage and projection accuracy."""
    if not all(_observed(checks, k) for k in TECHNICAL):
        return None
    uv = (checks["uv"].get("report") or {}).get("metrics") or {}
    mapped = uv.get("mappedFacePct")
    rows = [(part.get("bakeQuality") or {}) for part in baked.get("parts") or ()]
    if (
        not _number(mapped, 100)
        or not rows
        or not baked.get("baked")
        or baked.get("pendingPaint")
        or not all(
            _number(row.get("projectionHitRatio"), 1)
            and _number(row.get("errorPixelRatio"), 1)
            and row.get("activeUVPixels", 0) > 0
            for row in rows
        )
    ):
        return None
    projection = min(min(row["projectionHitRatio"], 1 - row["errorPixelRatio"]) for row in rows)
    return 2 * (sum(checks[k]["status"] == "passed" for k in TECHNICAL) + mapped / 100.0 + projection)


def assess(state):
    qa = state.get("qa") or {}
    checks = qa.get("checks") or {}
    verdict = state.get("verdict") or {}
    grades = verdict.get("grades") or {}
    evidence = verdict.get("evidence") or {}
    visual = qa.get("visual") or {}
    master = state.get("master") or {}
    low = state.get("low") or {}
    interfaces = state.get("interfaces") or {}
    moving = any(
        (c.get("joint") or {}).get("type") not in (None, "fixed")
        for c in (state.get("components") or {}).values()
        if c
    )
    # Only an explicit budget decision and its matching QA receipt waive the physics check.
    unrequested = ((state.get("budget") or {}).get("includeColliders") is False
                   and (checks.get("collision") or {}).get("status") == "not_requested")
    applies = [
        k for k in GAME if (k != "joints" or moving or (checks.get(k) or {}).get("status") != "not_applicable")
        and (k != "collision" or not unrequested)
    ]
    game = None
    if all(_observed(checks, k) for k in applies):
        game = 10 * sum(checks[k]["status"] == "passed" for k in applies) / len(applies)
    bound = _bound(state, master, evidence, visual)
    scores = {key: grades[key] if bound and _number(grades.get(key), 10) else None for key in assembly_review.AXES}
    scores["game"] = game
    scores["topology"] = _topology(checks, state.get("baked") or {})
    total = (
        sum(scores[k] * w / 10 for k, w in WEIGHTS.items()) if all(n is not None for n in scores.values()) else None
    )
    lod = ((checks.get("lod") or {}).get("report") or {}).get("metrics") or {}
    topo = ((checks.get("topology") or {}).get("report") or {}).get("metrics") or {}
    # A colour or silhouette discrepancy blocks sign-off without providing
    # evidence of a physical gap. Keep the two failure reasons independent.
    issues = verdict.get("issues") or []
    kinds = {issue.get("kind") for issue in issues}
    gates = {
        "sameDesign": bound,
        "masters": _integrity(master),
        "review": bool(verdict.get("accept") and not issues and not verdict.get("missing")),
        "structure": bool(
            interfaces.get("ok")
            and not interfaces.get("sendBacks")
            and not verdict.get("missing")
            and kinds.isdisjoint({"opening", "penetration", "motion"})
            and len(interfaces.get("clearanceGroups") or []) <= 1
        ),
        "delivery": bool(
            qa.get("passed")
            and not qa.get("faults")
            and not qa.get("notRun")
            and all((checks.get(k) or {}).get("status") == "passed" for k in [*TECHNICAL, *applies, "light_check"])
        ),
        "textures": "texture" not in kinds and ((checks.get("textures") or {}).get("colorChecks") or {}).get("passed") is True,
        "budget": bool(
            low.get("method") == "analytic"
            and topo.get("triangles")
            and topo["triangles"] <= (topo.get("triangleBudget") or 0)
        ),
        "lodContinuity": (
            (lod.get("visualContinuity") or {}).get("passed") is True
            and (lod.get("assemblyContinuity") or {}).get("passed") is True
        ),
    }
    return {
        "version": 1,
        "score": None if total is None else round(total, 2),
        "axes": {
            k: {
                "grade": None if scores[k] is None else round(scores[k], 4),
                "weight": w,
                "points": None if scores[k] is None else round(scores[k] * w / 10, 2),
            }
            for k, w in WEIGHTS.items()
        },
        "hardChecks": gates,
        "passed": all(gates.values()) and total is not None and total >= 90,
    }
