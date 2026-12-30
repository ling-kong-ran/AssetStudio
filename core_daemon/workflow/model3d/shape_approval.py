"""Keep an isolated shape decision across material-only edits with byte-identical geometry."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ... import glb_file, solid_surfaces
from ...store import file_digest


def geometry(path):
    """Use all accessor bytes, including UVs, tangents and face IDs, and exact surface assignments."""
    from .part_views import _evidence_hash

    doc, binary, chunks = glb_file.read(path)
    if not binary or chunks or doc.get("animations") or doc.get("skins") or doc.get("extensions"):
        return None
    bindings = [solid_surfaces.shape_slot(m.get("extras", {}).get("studioTile", {})) for m in doc.get("materials", [])]
    if not bindings or not all(bindings) or len(set(bindings)) != len(bindings):
        return None
    refs = []
    for item in doc.get("accessors", ()):
        if "bufferView" not in item or "sparse" in item or item.get("extensions"):
            return None
        view = doc["bufferViews"][item["bufferView"]]
        if view.get("extensions") or view["buffer"] != 0:
            return None
        start, size = view.get("byteOffset", 0), view["byteLength"]
        if start < 0 or size <= 0 or start + size > len(binary):
            raise ValueError("Invalid geometry buffer range")
        # Repacking shared images can renumber bufferViews without touching an accessor.
        # Its resolved bytes and stride identify the source. Preserve the offset within
        # that source, component format, count and every other interpretation field.
        layout = {k: v for k, v in item.items() if k != "bufferView"}
        refs.append([layout, view.get("byteStride"), hashlib.sha256(memoryview(binary)[start:start + size]).hexdigest()])
    if not refs:
        return None
    return _evidence_hash([bindings, refs, {k: doc.get(k) for k in ("scene", "scenes", "nodes", "meshes")}])


def intent(state, evidence):
    """The rendering context and original references stay bound even when only the PBR channels change."""
    from . import part_views

    if not state.get("editableFinishes") or state.get("meshComparison") or state["sheet"].get("baseline"):
        return None
    sheet = state["sheet"]
    part = state["part"]
    comp = state["component"]
    mesh = geometry(Path(part["glbPath"]))
    if mesh is None:
        return None
    context = {key: state.get(key) for key in ("prompt", "request", "priorFindings", "conceptSource", "measurement")}
    inputs = {key: sha for key, sha in evidence.items() if key not in {
        "comparison.png", "previous_finish.png", "current_lighting.png", "geometry.json"}}
    return part_views._evidence_hash([
        mesh, context, inputs, sheet.get("binding"), sheet["sha256"], part_views._extra_hashes(sheet),
        sheet.get("draftSource", {}).get("sha256"),
        {k: comp.get(k) for k in ("id", "label", "description", "details", "material")},
        [item for item in state.get("requiredFeatures") or [] if item["kind"] == "shape"],
    ])


def approved(report):
    """A material-only rejection can carry successful shape observations. Never reuse an unresolved shot."""
    if not report.get("shapeInput") or any(row["fix"] != "mat" for row in report["faults"]):
        return None
    proof = report.get("featureProof") or {}
    rows = {}
    for item in proof.get("items", ()):
        if item["kind"] != "shape":
            continue
        key = item["id"]
        result = proof["responses"][key]
        if key in proof["shots"] or result["status"] != "match" or "surface" in item:
            return None
        rows[key] = result
    return {"input": report["shapeInput"], "modelSha256": report["modelSha256"],
            "comparisonSha256": report["comparisonSha256"], "responses": rows}


def receipt(report):
    from .part_views import _evidence_hash

    return _evidence_hash({k: report.get(k) for k in (
        "componentId", "sheetSha256", "modelSha256", "comparisonSha256", "views", "featureProof",
        "shapeInput", "shapeReuse", "reopenShape")})


def selected(pair, key, needed):
    prior = (pair or {}).get("approvedShape")
    if not prior or not key or prior["input"] != key:
        return None
    if (prior["modelSha256"] != pair["previousSha256"] or prior["comparisonSha256"] != pair["comparisonSha256"]
            or set(prior["responses"]) != {item["id"] for item in needed if item["kind"] == "shape"}):
        raise ValueError("Shape approval does not belong to the previous comparison")
    return prior


REVIEW = """
The previous comparison has a checked shape decision. Vertex positions, normals, UVs, indices, surface
assignments, drawings and the shape request are unchanged. That decision is retained. Review the current
finish in every view, including coverage, lighting, cutouts, transmission and visibility of details.
A geometry correction reopens the earlier decision. For each such view also return
"reopenShape":{"<view>":{"previous":"evidence in previous_finish.png","current":"new contrary evidence in the current render"}}.
Brightness, coverage or roughness differences concern the surface. The complete assembly is reviewed separately.
"""


def reopens(raw, views):
    changed = {k for k, row in views.items() if row.get("fix") == "shape"}
    evidence = raw.get("reopenShape", {})
    if not isinstance(evidence, dict) or set(evidence) != changed:
        raise ValueError("Reopening an approved shape requires reopenShape with previous and current evidence per affected view.")
    for view, record in evidence.items():
        if (not isinstance(record, dict) or set(record) != {"previous", "current"}
                or not all(isinstance(value, str) and value.strip() for value in record.values())
                or record["previous"].strip() == record["current"].strip()):
            raise ValueError(f"{view}: give the earlier observation and the new evidence separately.")
    return evidence


def check(report):
    if "shapeInput" not in report and "shapeReuse" not in report:
        return
    if not report.get("shapeInput") or report.get("shapeReceipt") != receipt(report):
        raise ValueError("Shape evidence changed")
    if prior := report.get("shapeReuse"):
        pair = report["finishComparison"]
        proof = report.get("featureProof") or {}
        if (selected(pair, report["shapeInput"], proof.get("items", ())) != prior
                or file_digest(Path(pair["comparison"])) != prior["comparisonSha256"]
                or any(proof["responses"][key] != row for key, row in prior["responses"].items())):
            raise ValueError("Shape evidence no longer matches the reviewed comparison")
        reopens(report, report["views"])
