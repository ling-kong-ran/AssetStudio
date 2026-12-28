"""Re-open only the chosen geometric source of a rejected, automatically textured part.

Material revisions keep their existing UV by default. Rebuilding it is an explicit material
decision, checked against the original trial and the part actually inspected by the reviewer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ... import script_check
from ...i18n import tr
from ...motion_edit import _load_glb, _read_accessor
from ...store import Problem, file_digest
from . import build_choices, build_session, part_views


def invitation(state, cid, stage, requested):
    """Only automated, material-only work returned by this part's camera review can offer a new layout."""
    prior = (state.get("built") or {}).get(cid) or {}
    report = prior.get("viewReview") or {}
    if (stage != "mat" or requested or state.get("inputKind") == "edit"
            or state.get("finishLocks") or state.get("repaint") or state.get("circled")
            or state.get("reviewRound") or (state.get("viewRequests") or {}).get(cid)
            or prior.get("backend") != "blender" or not prior.get("selectedBuild")
            or prior.get("accepted") or report.get("passed") is not False or not report.get("faults")
            or any(fault["fix"] != "mat" for fault in report["faults"])
            or (state.get("buildFeedback") or {}).get(cid) != part_views.feedback(report["faults"])):
        return {}
    return {"sourceUVReview": report["comparisonSha256"]}


def _indices(doc, primitive):
    from ...delivery_audit import _geometry

    points, faces = _geometry(doc, primitive, np.eye(4))
    return faces, len(points)


def measurements(doc, side):
    """Summed UV area includes any overlap. Pixel counts refer to the declared atlas side."""
    rows = []
    for mesh in doc.gltf["meshes"]:
        for prim in mesh["primitives"]:
            faces, count = _indices(doc, prim)
            if "TEXCOORD_0" not in prim["attributes"]:
                raise ValueError("Missing UV0")
            uv = _read_accessor(doc, prim["attributes"]["TEXCOORD_0"], "VEC2")
            corners = np.bincount(faces.ravel().astype(np.intp), minlength=count)
            a, b, c = uv[faces].transpose(1, 0, 2)
            area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                                - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
            if not np.isfinite(area).all():
                raise ValueError("Invalid UV0")
            rows.append((len(area), count, np.count_nonzero((corners > 0) & (corners <= 2)),
                         np.count_nonzero(area * side ** 2 < 1.0), area.sum(dtype=np.float64)))
    return {"atlasSidePx": side, "triangles": int(sum(row[0] for row in rows)),
            "vertices": int(sum(row[1] for row in rows)), "verticesWithOneOrTwoFaces": int(sum(row[2] for row in rows)),
            "trianglesBelowOneTexel": int(sum(row[3] for row in rows)), "summedUvArea": float(sum(row[4] for row in rows))}


def _binding(ctx, state):
    if (not state.get("sourceUVReview") or state.get("start") != "mat" or state.get("assemblyRevision")
            or not ctx.never_asks or state.get("circled") or state.get("orbitPictures")):
        raise ValueError("This job does not authorize a UV change")
    prior = state["previous"]
    cid = state["component"]["id"]
    review = part_views.previous_report(state)
    if (review.get("passed") is not False or review["comparisonSha256"] != state["sourceUVReview"]
            or not review["faults"] or any(f["fix"] != "mat" for f in review["faults"])
            or state["request"] != part_views.feedback(review["faults"])):
        raise ValueError("This request does not match the recorded material feedback")
    script_hash = build_session.script_digest(prior, cid=cid)
    folder = Path(prior["scriptPath"]).parent
    owner = build_session.GeometryReview(ctx, cid, state["sheet"])
    source_run, script, geometry, mesh_hash = build_choices.replay_selection(
        ctx.store, owner, folder, prior["selectedBuild"])
    recorded = ctx.records.run(source_run) or {}
    job = ctx.records.run(ctx.run_id) or {}
    output = (recorded.get("output") or {}).get("output") or {}
    if (recorded.get("status") != "completed" or recorded.get("graph") != "build"
            or recorded.get("root_run_id") != ctx.root_run_id or recorded.get("component_id") != cid
            or not recorded.get("parent_interrupt_id") or not job.get("parent_run_id")
            or recorded.get("parent_run_id") != job["parent_run_id"]
            or (recorded.get("policy") or {}).get("asks") != "never"
            or (recorded.get("input") or {}).get("start") != "shape"
            or any(output.get(k) != prior[k] for k in ("selectedBuild", "sha256", "scriptSha256", "materials"))
            or hashlib.sha256(script).hexdigest() != script_hash):
        raise ValueError("The reviewed model is not the output of this automatic build")
    script_check.check_blender_script(script.decode("utf-8-sig"))
    return ({"selectedBuild": prior["selectedBuild"], "scriptSha256": script_hash, "sourceSha256": mesh_hash,
             "modelSha256": prior["sha256"], "comparisonSha256": state["sourceUVReview"]}, script, geometry)


def _proof(doc, *, raw=False, replay=False):
    """Compare named surfaces, transforms and de-indexed corners, never weld by spatial proximity."""
    gltf = doc.gltf
    if any(gltf.get(k) for k in ("skins", "animations")) or (raw and gltf.get("textures")):
        raise ValueError("A textured source, animation or skin must keep its own UVs")
    geometry = {k: gltf.get(k) for k in ("scene", "scenes", "nodes")}
    if raw:
        geometry["materials"] = gltf.get("materials")
    else:
        from .surface import _domains_of

        geometry["surfaceBindings"] = {key: [entry["node"], entry["primitives"]]
                                       for key, entry in _domains_of(doc)["domains"].items()}
    geometry["meshes"] = []
    for mesh in gltf["meshes"]:
        primitives = []
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if (prim.get("targets") or set(attrs) - {"POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"}
                    or (replay and "TEXCOORD_0" in attrs)):
                raise ValueError("Authored UVs, additional vertex data or morph targets cannot be replaced")
            faces, _ = _indices(doc, prim)
            item = {"triangles": len(faces)}
            for key in (("POSITION", "NORMAL") if raw else ("POSITION",)):
                values = _read_accessor(doc, attrs[key], "VEC3")
                item[key] = hashlib.sha256(np.ascontiguousarray(values[faces])).hexdigest()
            if raw:
                item["material"] = prim.get("material")
            primitives.append(item)
        geometry["meshes"].append(primitives)
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def _checked_source(ctx, state):
    proof, script, path = _binding(ctx, state)
    raw = _load_glb(path)
    proof["raw"] = _proof(raw, raw=True)
    proof["mesh"] = _proof(raw)
    if file_digest(path) != proof["sourceSha256"]:
        raise ValueError("The selected geometry changed")
    return proof, script


def proposal(ctx, state, doc, side):
    if not state.get("sourceUVReview") or state.get("unwrapped") or state.get("feedback"):
        return {}, None
    try:
        info = measurements(doc, side)
        proof, _ = _checked_source(ctx, state)
        if proof["mesh"] != _proof(doc):
            raise ValueError("The reviewed triangles or transforms differ from the selected source")
    except (Problem, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        if isinstance(exc, Problem) and exc.status not in (400, 404, 409, 422):
            raise
        ctx.log(tr("未能核实建模原稿，本次只能保留原 UV 修改材质。{reason}", reason=str(exc)))
        return {"sourceAvailable": False}, None
    return {**info, "sourceAvailable": True}, proof


INSTRUCTION = (
    "\nparts.json.uv measures the reviewed UV0 at atlasSidePx. summedUvArea adds triangle areas in normalized "
    "texture space, counting any overlaps. trianglesBelowOneTexel counts triangles below one pixel of area. "
    "verticesWithOneOrTwoFaces counts indexed vertices used by one or two triangles. The default keeps these UVs. "
    "Only if sourceAvailable is true you may include top-level uvLayout in your groups or edits response: "
    "\"current\" keeps the layout, \"source\" reruns the selected geometry source and unwraps again before baking. "
    "The latter takes extra time and requires identical geometry, no authored UVs and the same material surfaces."
)


def choose(raw, proof, parts):
    """Do not consume a direct material entry whose explicit surface ID happens to be uvLayout."""
    if "uvLayout" not in raw or (set(raw) == set(parts) and isinstance(raw["uvLayout"], dict)):
        return raw, None
    layout = raw["uvLayout"]
    if layout not in ("current", "source"):
        raise ValueError("uvLayout must be current or source")
    if layout == "source" and not proof:
        raise ValueError("uvLayout=source is unavailable: the reviewed source or authorization is missing")
    return {k: v for k, v in raw.items() if k != "uvLayout"}, proof if layout == "source" else None


def failed(reason):
    return Problem(422, tr("无法用选定原稿重新展开 UV。请回到材质步骤保留原 UV，或重新核实原稿。{reason}", reason=str(reason)),
                   code="WORKFLOW_UV_SOURCE")


def replay(ctx, state, out):
    choice = state["sourceUVChoice"]
    try:
        proof, script = _checked_source(ctx, state)
        if proof != choice or proof["mesh"] != _proof(_load_glb(Path(state["previous"]["glbPath"]))):
            raise ValueError("The prior selection changed")
        saved, mesh, meta = out / "source.py", out / "raw.glb", out / "source.json"
        saved.write_bytes(script)
        from .build import direct_shape

        direct_shape(ctx, saved, mesh, meta)
        if (file_digest(saved) != proof["scriptSha256"]
                or _proof(_load_glb(mesh), raw=True, replay=True) != proof["raw"]):
            raise ValueError("The selected source changed its positions, normals, transforms or materials")
        ctx.log(tr("已核实原稿的逐面坐标、法线和材质绑定，正在重新展开 UV。"))
        return mesh
    except (Problem, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        if isinstance(exc, Problem) and exc.status not in (400, 404, 409, 422):
            raise
        raise failed(exc) from exc


def verify(mesh, proof, materials):
    from . import surface

    try:
        doc = _load_glb(mesh)
        if _proof(doc) != proof["mesh"]:
            raise ValueError("Rebuilding the UV layout changed the geometry")
        if set(surface._domains_of(doc)["parts"]) != set(materials):
            raise ValueError("Rebuilding the UV layout changed the addressed surfaces")
    except (Problem, OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        if isinstance(exc, Problem) and exc.status not in (400, 404, 409, 422):
            raise
        raise failed(exc) from exc
