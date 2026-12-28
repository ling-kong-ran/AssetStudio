"""Finished effects of the active project, newest first."""

from __future__ import annotations

from pathlib import Path


def finished(store, records, project):
    """One row per finished run whose files are still there. `file` and `preview` are paths inside the run's folder, `itemId` is the id
    the effect has on the stage."""
    rows, missing = [], 0
    for run in records.finished_vfx(project):
        digest, root = run["digest"], run["root_run_id"] or run["run_id"]
        folder = Path(store.root) / "workflow_runs" / root
        if not (folder / digest["file"]).is_file() or not (folder / digest["preview"] / "stage.png").is_file():
            missing += 1
            continue
        rows.append({"id": run["run_id"], "runId": root, "projectId": run["project_id"], "name": digest["name"], "brief": run["title"],
                     "category": digest["category"], "itemId": digest.get("resultId"), "referenceStatus": digest.get("referenceStatus", "unverified"),
                     "mediaDecision": digest.get("mediaDecision"), "hasReferenceChecks": bool(digest.get("checks")),
                     "originPreset": digest.get("originPreset"), "file": digest["file"], "preview": digest["preview"], "updatedAt": run["updated_at"]})
    return {"items": rows, "missing": missing}
