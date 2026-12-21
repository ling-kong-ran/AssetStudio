"""Desktop projection of local single-concept jobs. No script or absolute path exposure."""

from __future__ import annotations

import json
from pathlib import Path

from .model_critic import localize_reason
from .single_asset import _folder, _public, _read, not_reviewed_reason
from .store import Problem

_DOWNLOADS = {
    "model.glb": ("path", "model/gltf-binary"),
    "godot.zip": ("bundlePath", "application/zip"),
    "engines.zip": ("engineBundlePath", "application/zip"),
}
_VIEWS = ("front", "side", "back", "top")


def _clearance(assembly):
    mesh = assembly.get("mesh")
    if not mesh:
        return None
    pairs = mesh.get("pairs", [])
    ranking = {
        "uncertain": 0,
        "contained": 1,
        "crossing": 2,
        "penetrating": 3,
        "touching": 4,
        "clear": 5,
    }
    ordered = sorted(
        pairs,
        key=lambda p: (
            ranking[p["state"]],
            -p.get("smallerVolumePct", 0),
            p["distance"],
        ),
    )
    return {
        "status": mesh["status"],
        "seconds": mesh.get("seconds"),
        "rotation": mesh.get("rotation"),
        "groups": len(mesh.get("groups", [])),
        "count": len(pairs),
        "overlaps": sum(
            p["state"] in ("contained", "penetrating", "crossing") for p in pairs
        ),
        "pairs": [
            {
                k: p.get(k)
                for k in (
                    "nodes",
                    "state",
                    "distance",
                    "smallerVolumePct",
                    "volumeUnknown",
                )
            }
            for p in ordered[:32]
        ],
    }


def _joints(block):
    if not block:
        return {"ready": True, "status": "none", "moving": 0, "colliding": []}
    moving = [r for r in block["joints"] if r["type"] != "fixed"]
    return {"ready": block["ready"], "status": block["status"] if moving else "none", "moving": len(moving),
            "colliding": [r["name"] for r in moving if r.get("hits")]}


def recent(store, limit=10, *, project: str | None = None):
    from . import projects

    base = store.exports / "single_assets"
    paths = sorted(
        base.glob("sa_*/job.json"), key=lambda f: f.stat().st_mtime, reverse=True
    )
    items = []
    for path in paths:
        try:
            root = _folder(store, path.parent.name)
            if root.resolve().parent != base.resolve():
                continue
            job = _public(_read(root))
            if job["id"] != root.name:
                continue
            item = {
                k: job[k]
                for k in (
                    "id",
                    "stage",
                    "name",
                    "quality",
                    "usage",
                    "maxImageCalls",
                    "timeBudget",
                    "maxPreviews",
                    "remainingSeconds",
                    "elapsedSeconds",
                    "overBudget",
                    "triangleBudget",
                )
            }
            item["selectedRevision"] = job.get("selectedRevision")
            item["draftId"] = job.get("draftId")
            item["conceptCheck"] = job.get("conceptCheck")
            item["accepted"] = job.get("accepted", {}).get("revision")
            # Jobs accepted before the review existed were only ever below the outline bar.
            item["acceptedBelow"] = job.get("accepted", {}).get("below", ["outline"]) if item["accepted"] else []
            sheet = job["turnaround"]
            item["turnaround"] = {
                "status": sheet["status"],
                "source": sheet.get("source"),
                "dimensions": sheet.get("dimensions"),
                "consistency": {
                    "consistent": sheet["consistency"]["consistent"],
                    "trusted": sheet["consistency"].get("trusted", ["front", "side"]),
                    "repairs": sheet["consistency"].get("repairs", []),
                }
                if sheet.get("consistency")
                else None,
            }
            item["busy"] = (root / "active").exists()
            item["downloads"] = [
                k
                for k, (key, _) in _DOWNLOADS.items()
                if job.get("delivery", {}).get(key)
            ]
            item["revisions"] = []
            for row in job["revisions"]:
                check = row["check"]
                compared = check.get("turnaround")
                item["revisions"].append(
                    {
                        "revision": row["revision"],
                        "asset": row["sourceAsset"],
                        "triangles": check["triangles"],
                        "meshCount": check["meshCount"],
                        "buildSeconds": row.get("buildSeconds"),
                        "views": {v: {k: compared["views"][v][k] for k in ("match", "iou")} for v in _VIEWS}
                        if compared
                        else None,
                        "meanMatch": compared["meanMatch"] if compared else None,
                        "ready": compared["ready"] if compared else None,
                        "stale": row["revision"] in job["staleRevisions"],
                        "trusted": compared["trustedViews"] if compared else [],
                        "mesh": _clearance(check.get("assembly", {})),
                        "review": {k: check["review"].get(k) for k in
                                   ("available", "reason", "shape", "surface", "clean", "defects", "pass", "bar")}
                        | {"reason": localize_reason(check["review"].get("reason"))}
                        if check.get("review") else _not_run(check),
                        "blockers": check["blockers"],
                        "joints": _joints(check.get("joints")),
                        "parts": list(row["inventory"]),
                        "warnings": list(
                            dict.fromkeys(
                                check["warnings"]
                                + (
                                    job.get("delivery", {}).get("warnings", [])
                                    if row["revision"] == job.get("selectedRevision")
                                    else []
                                )
                            )
                        ),
                    }
                )
            items.append(item)
        except (OSError, KeyError, Problem, json.JSONDecodeError):
            continue
    return projects.filter_items(store, "single_asset", items, project=project)[: max(1, int(limit))]


def _not_run(check):
    """A revision whose outlines miss the drawings is not reviewed yet: say so instead of showing nothing."""
    if check.get("turnaround", {}).get("ready") is not False:
        return None
    return dict.fromkeys(("shape", "surface", "clean", "defects", "pass", "bar")) | {
        "available": False, "reason": not_reviewed_reason(check)}


def media(store, key, variant, revision):
    root = _folder(store, key)
    if root.resolve().parent != (store.exports / "single_assets").resolve():
        raise Problem(404, "Unknown job")
    state = _read(root)
    base, mime = root, "image/png"
    if variant in _DOWNLOADS and state["stage"] == "completed":
        field, mime = _DOWNLOADS[variant]
        base = store.exports / "game_assets"
        path = store.resolve(state["delivery"].get(field) or "")
        if path.suffix != Path(variant).suffix:
            raise Problem(404, "Download unavailable")
    elif variant == "concept":
        path = root / "concept.png"
    elif variant == "rulers":
        path = root / "views" / "rulers.png"
    elif variant in _VIEWS:
        path = root / "views" / (variant + ".png")
    elif variant == "check" and 1 <= revision <= len(state["revisions"]):
        path, mime = root / f"v{revision}" / "check.jpg", "image/jpeg"
    elif variant == "poses" and 1 <= revision <= len(state["revisions"]):
        path, mime = root / f"v{revision}" / "joints.jpg", "image/jpeg"
    else:
        raise Problem(404, "Unknown media")
    path = path.resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise Problem(404, "Media unavailable")
    return path, mime
