"""Resume a failed automatic material correction from a previous base-colour-only review."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ... import finish_layers, solid_surfaces
from ...i18n import tr
from ...motion_edit import _load_glb, _save_glb
from ...store import Problem, file_digest
from . import inspection, part_views


def _eligible(row):
    prior = row.get("previous") or {}
    review = prior.get("viewReview") or {}
    if (row.get("start") != "mat" or row.get("assemblyRevision") != 0 or prior.get("backend") != "procedural"
            or review.get("passed") is not False or "studio" in review or not review.get("faults")
            or not all(item["fix"] == "mat" for item in review["faults"])
            or not row.get("comparison") or row["comparison"] != review.get("comparison")
            or review.get("binding") != (row.get("sheet") or {}).get("binding")):
        return False
    # Old checkpoints saved a concatenation of a possible user change and automated feedback. Only the exact
    # unmodified automatic record may be superseded. Never infer instructions from the human-readable observations.
    return row.get("request") == part_views.feedback(review["faults"])


def _optical_copy(ctx, cid, previous, palette):
    """Existing masters are immutable. Add the declared glTF optics only to the new worker's copy."""
    recipe, used = inspection.finish_recipe(cid, previous)
    source = part_views.checked_mesh(cid, previous)
    doc = _load_glb(source)
    try:
        finishes = {mat["name"]: mat["extras"]["studioTile"]["parameters"] for mat in doc.gltf["materials"]}
        if not finishes or set(finishes) != used:
            raise ValueError("finish bindings")
        expected = solid_surfaces.validate_palette(recipe["palette"])
        current = solid_surfaces.validate_palette(palette)
        if any(params != expected[name] or params != current[name]
               for name, params in solid_surfaces.validate_palette(finishes).items()):
            raise ValueError("finish parameters")
        missing = False
        for mat in doc.gltf["materials"]:
            for key, value in finish_layers.optics(expected[mat["name"]]).items():
                actual = mat.get("extensions", {})
                if key in actual and actual[key] != value:
                    raise ValueError(key)
                if key not in actual or key not in doc.gltf.get("extensionsUsed", ()):
                    missing = True
        if not missing:
            return previous
        finish_layers.optical_layers(doc)
        path = ctx.new_dir() / "surfaces.glb"
        _save_glb(doc, path)
        return {**previous, "glbPath": str(path), "mapsPath": str(path), "sha256": file_digest(path)}
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise Problem(422, tr("无法核对部件 {id} 的材质和建模记录，请重新生成该部件", id=cid),
                      code="WORKFLOW_BAD_SELECTION") from exc


def on_retry(ctx, state):
    """Only called on explicit retry of the failed shape node. Keep other members' tasks and feedback untouched."""
    members, drafts, retained = dict(state["members"]), dict(state.get("drafts") or {}), []
    for cid, row in members.items():
        if not _eligible(row):
            continue
        ctx.check_cancelled()
        prior, sheet = row["previous"], row["sheet"]
        old = prior["viewReview"]
        part_views.checked_report(cid, {"part": prior, "sheet": sheet}, old)
        copy = _optical_copy(ctx, cid, prior, state["design"]["palette"])
        given = part_views._assignment({**state, "built": {cid: copy}, "components": {cid: row["component"]},
                                        "sheets": {cid: sheet}}, cid)
        ctx.log(tr("正在按原稿复核 {id} 的查看器材质和实体轮廓，保留之前的审核记录", id=cid))
        key = hashlib.sha256((cid + old["comparisonSha256"] + copy["sha256"]).encode()).hexdigest()
        result = ctx.kept("material-review:" + key, lambda: part_views.inspect(ctx, given))
        part_views.checked_mesh(cid, copy)
        part_views.checked_mesh(cid, prior)
        findings = part_views.checked_report(cid, given, result)
        if not result.get("studio"):
            raise part_views._missing(cid)
        fresh = {**copy, "viewReview": {**result, "binding": sheet["binding"], "materialRecheck": {
            "modelSha256": prior["sha256"], "comparisonSha256": old["comparisonSha256"]}}}
        drafts[cid] = fresh
        if findings["passed"]:
            retained.append(cid)
        members[cid] = {**row, "previous": fresh, "comparison": result["comparison"],
                        "start": "shape" if any(item["fix"] == "shape" for item in findings["faults"]) else "mat",
                        "request": part_views.feedback(findings["faults"]) or None}
    return {**state, "members": members, "drafts": drafts}, retained
