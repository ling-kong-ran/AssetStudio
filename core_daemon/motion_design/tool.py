"""The motion tool checks and publishes the same bytes as the design workflow."""

from __future__ import annotations

import uuid
from pathlib import Path

from .. import agent_files, ai, motion_doc
from ..i18n import tr
from ..store import inspect_glb_bytes_meta
from ..workflow import media_review, procs
from . import make, program, skin


def from_design(store, design, sources, *, name, parent, target, prompt, category, reviewed, script=None):
    """category is supplied only by the save action. Preview never creates a library entry."""
    model_id = make.target(store, parent, target)
    if model_id:
        store.check_asset_access(model_id)
    if script is not None:
        if parent:
            store.check_asset_access(parent)
        prior = make.of_asset(store, parent) if parent else None
        design = program.compute(store, script, variable="design", before=prior["design"] if prior else None)
    solved, found = make.checked(design, sources, store)
    keyed = motion_doc.kept(store, parent) if parent else None
    candidate = make.build(store, design, sources, solved=solved, name=name, model_id=model_id, parent_id=parent, prompt=prompt, keyed=keyed)
    report = {"problems": [one.out() for one in found], "sha256": candidate.sha256}
    if keyed is not None:
        report["poseKeysLeftOut"] = [{"bone": key.bone, "frame": key.frame} for key in candidate.left]
    if category is not None:
        record = make.publish(store, candidate, category=category, source="mcp", parent_id=parent, reviewed=reviewed)
        return {"asset": record, **report}

    folder = (agent_files.preview_folder(store) or Path(store.exports)) / "motion_designs" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    if script is not None:
        report["design"] = design
    with procs.span("render"):
        if model_id and inspect_glb_bytes_meta(candidate.data)["mesh_count"]:
            views = skin.Views(candidate.data, store=store, asset_id=model_id)
            review = media_review.Review(ai.here(store), media_review.VIDEO, False, "", "", False)
            movie, count, shown = skin.gallery(folder, review, views, design, solved)
            facts = views.measurements(design, solved, [])
            report.update(videoPath=str(movie), frames=count, measurements=[one.out() for one in facts])
            if shown.get("guides"):
                report["guides"] = shown["guides"]
            if views.warnings:
                report["warnings"] = views.warnings
        else:
            if model_id:
                report["warnings"] = [tr("目标骨架没有可见网格，画面为标准骨架预览，未检查角色表面")]
            if keyed:
                solved, _ = make.with_keys(store, keyed, solved, loop=design["loop"])
            shown = make.pictures(design, solved, folder, "motion")
    procs.log(tr("动作关键时刻"), picture=Path(shown["sheetPath"]))
    return {**report, "sheetPath": shown["sheetPath"], "filmPath": shown["filmPath"], "seconds": shown["seconds"]}
