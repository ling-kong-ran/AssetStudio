"""Surface side of the part build graph: `uv`, `mat`, `maps`, `partcheck`, `partreview` and the rework loop.

`build.py` re-exports everything here. A rework is decided by `judge_partcheck` / `judge_partreview` (or by a person
at the gate) and written into the state by `apply_*`; `route_*` only reads it back. The marker lives in
`checks["next"]` / `review["next"]` because the state schema is fixed.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

from ... import ai, blender, component_checks, component_inspection, component_sheets, deliver, material_process, provider_login
from ...i18n import tr
from ...motion_edit import _load_glb
from ...scripts import studio_bakes, studio_materials
from ...stage_quality import check_uvs
from ...store import Problem, file_digest
from .. import gates, inputs, procs
from ..types import InterruptRequest, NodeSpec, ResumeDecision
from . import sheet_camera
from . import review_decision
from .state import modelling_brief

logger = logging.getLogger(__name__)

BACKENDS = ("blender", *provider_login.SITES)
# Faults of the UV audit that stop a part; density and packing are delivery concerns (the `bake` node re-unwraps).
_UV_BLOCKING = ("no_overlap", "every_face_mapped", "angle_stretch", "area_distortion")
_DEFAULT_NAME = re.compile(
    r"^(cube|sphere|cylinder|cone|plane|torus|circle|mesh|object|icosphere|empty|node|suzanne)([._ -]?\d+)?$",
    re.IGNORECASE,
)
_VIEW_ORDER = ("iso", "front", "right", "top", "reverse", "underside")


def component_id(state: dict[str, Any]) -> str:
    return str((state.get("component") or {}).get("id") or "part")


def attempt_of(state: dict[str, Any]) -> int:
    return max(1, int(state.get("attempt") or 1))


def first_glb(*sources: dict[str, Any] | None) -> Path | None:
    for source in sources:
        path = (source or {}).get("glbPath")
        if path and Path(path).is_file():
            return Path(path)
    return None


def _kept_shape(state: dict[str, Any]) -> dict[str, Any] | None:
    """The earlier version, for a run that starts from its geometry. It is a source, never the result of the run."""
    return state.get("previous") if _locked(state) else None


def final_glb(state: dict[str, Any]) -> Path | None:
    return first_glb(state.get("textured"), state.get("unwrapped"), state.get("shape"))


def wishes(state: dict[str, Any]) -> str:
    """What the version to build has to change: what this build was started for, which a rework still has to meet, and what
    was wrong with the last version."""
    return "\n".join(dict.fromkeys(text for text in (state.get("request"), state.get("feedback")) if text))


def _reference_context(state):
    """Describe only the optional images assigned here. An absent file must never be suggested to the agent."""
    if crop := (state.get("component") or {}).get("cropPath"):
        yield "concept_crop.png", Path(crop), "the component's region in the concept"
    if state.get("conceptPath") and sheet_camera.projected(state.get("sheet") or {}):
        yield "concept.png", Path(state["conceptPath"]), "the whole design, including finish and lighting context"


def reference_guide(state: dict[str, Any]) -> str:
    sheet = state.get("sheet") or {}
    lines = []
    if sheet.get("baseline"):
        lines.append("sheet.png shows the original before editing. Requested changes take precedence over this baseline.")
    elif sheet:
        lines.append("sheet.png contains the assigned part's views.")
    lines.extend(f"{name} is {role}." for name, _, role in _reference_context(state))
    if evidence := sheet_camera.evidence(sheet):
        lines.append(evidence)
    return "\n".join(lines)


def reference_files(state: dict[str, Any]) -> dict[str, Path]:
    """An independent projection also needs the whole concept for finish and lighting context."""
    from . import sheets

    cid, sheet = component_id(state), state.get("sheet") or {}
    sheets._verify_file(sheet, cid)
    if sheet.get("componentId") != cid:
        raise Problem(422, tr("部件 {id} 的四视图缺失或已改变，请重做四视图", id=cid), code="WORKFLOW_SHEET_CHANGED")
    files = {"sheet.png": Path(sheet["path"])}
    files.update({name: path for name, path, _ in _reference_context(state)})
    sheet_camera.attach(files, sheet)
    return files


def _faulty(state: dict[str, Any]) -> dict[str, Any]:
    """The version that `wishes` are about, {"attempts", "renders"}: the one this run sent back last, else the one it was started to change."""
    return state["refused"] if state.get("refused") else (state.get("previous") or {}) if state.get("request") else {}


def faulty_pictures(state: dict[str, Any], *, covered=()) -> list[tuple[str, Path, str]]:
    """The pictures in which the faults were seen that this step has to correct: name, file and what it shows."""
    found = []
    for name, path in (_faulty(state).get("renders") or {}).items():
        if name not in covered and Path(path).is_file():
            found.append((f"last_version_{name}.png", Path(path), f"the last version of this part, in which the faults were seen ({name})"))
    whole = state.get("assemblyComparison")
    if whole and Path(whole).is_file():
        found.append(("assembly_comparison.png", Path(whole), "the concept beside the whole model, with an earlier version of this part in it, "
                      "as the review of the whole model saw it"))
    for number, path in enumerate(state.get("circled") or [], 1):
        found.append((f"circled_{number}.png", Path(path), "what the person circled on the whole model when they asked for this change"))
    for name, path in (state.get("orbitPictures") or {}).items():
        found.append((name, Path(path), "the view of the whole assembly annotated by the person for this part"))
    return found


def add_faulty(state: dict[str, Any], files: dict[str, Path], *, covered=()) -> str:
    """Lays them beside the `files` of a question. Returns what the question has to say about them."""
    found = faulty_pictures(state, covered=covered)
    files.update({name: path for name, path, _ in found})
    return "".join(f"\n{name} shows {what}." for name, _, what in found)


def earlier_picture(state: dict[str, Any]) -> Path | None:
    """The picture of this part alone that an earlier version was built from."""
    source = (state.get("best") or state.get("previous") or {}).get("singlePath")
    return Path(source) if source and Path(source).is_file() else None


def glb_summary(path: Path) -> dict[str, Any]:
    """Triangle count and the names of the mesh nodes, read from the glTF JSON only."""
    gltf = _load_glb(Path(path)).gltf
    meshes, accessors = gltf.get("meshes") or [], gltf.get("accessors") or []
    parts: list[str] = []
    triangles = 0
    for index, node in enumerate(gltf.get("nodes") or []):
        if node.get("mesh") is None:
            continue
        parts.append(str(node.get("name") or f"node_{index}"))
        for prim in meshes[node["mesh"]].get("primitives", []):
            if prim.get("mode", 4) == 4:
                triangles += accessors[prim.get("indices", prim["attributes"]["POSITION"])]["count"] // 3
    return {"triangles": triangles, "parts": parts}


def request(
    state: dict[str, Any],
    title: str,
    summary: str,
    items: list[dict[str, Any]],
    options: list[dict[str, Any]],
    *,
    kind: str = "gallery_review",
    data: dict[str, Any] | None = None,
) -> InterruptRequest:
    best = state.get("best") or {}
    return {
        "kind": kind,
        "title": title,
        "summary": summary,
        "items": items,
        "assetId": best.get("assetId"),
        "options": options,
        "expiresAt": None,
        "data": {"componentId": component_id(state), **(data or {})},
    }  # type: ignore[return-value]


def images(renders: dict[str, str] | None, limit: int = 6) -> list[dict[str, Any]]:
    items = []
    for name, path in list((renders or {}).items())[:limit]:
        items.append({"id": name, "label": name, "imagePath": path, "status": "pending"})
    return items


def approve_abort() -> list[dict[str, Any]]:
    return [
        {"action": "approve", "label": tr("没问题，继续"), "style": "primary"},
        {"action": "abort", "label": tr("停止"), "style": "danger"},
    ]


def approve_redo_abort() -> list[dict[str, Any]]:
    return [
        {"action": "approve", "label": tr("没问题，继续"), "style": "primary"},
        {"action": "revise", "label": tr("按我的意见重做"), "style": "secondary", "requiresNote": True},
        {"action": "abort", "label": tr("停止"), "style": "danger"},
    ]


def part_label(state: dict[str, Any]) -> str:
    comp = state.get("component") or {}
    return str(comp.get("label") or comp.get("id") or "")


# ---------------------------------------------------------------- uv


def _atlas_size(state: dict[str, Any]) -> int:
    return _budget(state)["texMax"]


def _run_blender(ctx: Any, script: str, args: list[Any], *, cwd: Path, what: str, writes: list[Path],
                 limit: str) -> dict[str, str | None] | None:
    """`args` starts with the model. None when the script ran, otherwise what is wrong with the part, with the code the script
    gave it. A part that is not done within the time limit is too heavy: that is a fault of the part, and trying the same one
    again would end the same way. A Blender that is missing or crashed has said nothing about the part: the step fails, and
    taking up the run repeats it."""
    try:
        blender.run(material_process.SCRIPTS_DIR / script, args, cwd=cwd, what=what, writes=writes,
                    limit=limit, reads=[args[0]], store=ctx.store)
    except (blender.NotInstalled, blender.Crashed):
        raise
    except blender.BlenderError as exc:
        return {"error": exc.user_message, "code": exc.code}
    return None


def _or_stop(state: dict[str, Any], failed: dict[str, str | None]) -> dict[str, str | None]:
    """What a step leaves behind that could not do its work. An edit without new geometry has nothing else to show: when no
    attempt is left the run stops here, and running it again does this step again."""
    if final_glb(state) is None and not state.get("best") and attempt_of(state) > _max_rework():
        raise Problem(502, str(failed["error"]), code=failed.get("code") or "WORKFLOW_PART_NOT_BUILT")
    return failed


def uv(state: dict[str, Any]) -> dict[str, Any]:
    from . import source_uv

    ctx: Any = gates.context()
    choice = state.get("sourceUVChoice")
    source = first_glb(state.get("shape"), _kept_shape(state))
    if source is None and not choice:
        return {"unwrapped": {}}
    out = ctx.new_dir()
    if choice:
        source = source_uv.replay(ctx, state, out)
    target, report = out / "unwrapped.glb", out / "unwrap_report.json"
    retry = (state.get("checks") or {}).get("next") == "uv" or state.get("start") == "uv"
    options = {"atlasSize": _atlas_size(state), "creaseDeg": 35.0 if retry else 43.0}
    if not retry and not choice:
        try:
            gltf = _load_glb(source).gltf
            primitives = [p for mesh in gltf.get("meshes", []) for p in mesh.get("primitives", [])]
            if primitives and all("TEXCOORD_0" in p.get("attributes", {}) for p in primitives):
                audit = check_uvs(source)
                valid = {row["name"] for row in audit["checks"] if row["passed"]}
                if set(_UV_BLOCKING) <= valid:
                    # Copy byte-for-byte. Re-export can reorder secondary UVs and rewrite texture bindings.
                    shutil.copyfile(source, target)
                    saved = {"unwrap": {"preserved": True}, "objects": [{"name": p} for p in glb_summary(source)["parts"]],
                             "atlasSize": options["atlasSize"], "audit": audit}
                    report.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
                    return {"unwrapped": {"glbPath": str(target), "report": saved}}
                if gltf.get("textures") and set(_UV_BLOCKING) - valid == {"no_overlap"}:
                    options["repackOnly"] = True
        except (Problem, ValueError, KeyError, IndexError) as exc:
            logger.warning("Input UV audit unavailable for %s, trying Blender: %s", source, exc)
            ctx.log(f"uv: input UV audit unavailable ({str(exc)}), running Blender unwrap")
    if retry:
        options["marginPx"] = max(8, options["atlasSize"] // 128)
    failed = _run_blender(ctx, "blender_unwrap.py", [source, target, report, json.dumps(options)], cwd=out,
                          what=tr("UV 展开"), writes=[target, report], limit="wait.blender_unwrap")
    if failed:
        if choice:
            raise source_uv.failed(failed["error"])
        return {"unwrapped": _or_stop(state, failed)}
    from . import packed_uv

    saved = json.loads(report.read_text(encoding="utf-8"))
    try:
        saved["packedUV"] = packed_uv.check(target, options["atlasSize"], generated=not options.get("repackOnly"))
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        reason = tr("UV 不合格：{detail}", detail=str(exc))
        if choice:
            raise source_uv.failed(reason) from exc
        return {"unwrapped": _or_stop(state, {"error": reason, "code": "UV_INVALID"})}
    if choice:
        source_uv.verify(target, choice, state["materials"])
        saved["sourceReplay"] = choice
    saved["glbBytes"] = target.stat().st_size
    report.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    if choice:
        return {"unwrapped": {"glbPath": str(target), "sha256": file_digest(target), "report": saved},
                "sourceUVChoice": {}}
    return {"unwrapped": {"glbPath": str(target), "report": saved}}


def route_uv(state: dict[str, Any]) -> str | None:
    if (state.get("unwrapped") or {}).get("error"):
        return "partcheck"
    recipe = state.get("materials") or (state.get("previous") or {}).get("materials")
    retry = (state.get("checks") or {}).get("next") == "uv" or state.get("start") == "uv"
    if (retry or ((state.get("unwrapped") or {}).get("report") or {}).get("sourceReplay")) and recipe:
        return "maps"
    return None


def review_uv(state: dict[str, Any]) -> InterruptRequest:
    report = (state.get("unwrapped") or {}).get("report") or {}
    text = tr("已展开 {n} 个部件的 UV。", n=len(report.get("objects") or []))
    return request(state, tr("UV 展开"), text, [], approve_abort(), kind="form_confirm")


# ---------------------------------------------------------------- mat


def _check_recipe(raw: dict[str, Any], parts: list[str], *, nodes=()) -> dict[str, Any]:
    plan = raw.get("materials") if isinstance(raw.get("materials"), dict) else raw
    if isinstance(plan, dict) and isinstance(plan.get("groups"), list):
        expanded = {}
        for group in plan["groups"]:
            if not isinstance(group, dict) or not isinstance(group.get("indices"), list) or not group["indices"]:
                raise ValueError("Every surface group needs nonempty indices")
            stack = {key: value for key, value in group.items() if key != "indices"}
            for i in group["indices"]:
                if type(i) is not int or not 0 <= i < len(parts) or parts[i] in expanded:
                    raise ValueError(f"Unknown or duplicate material index: {i}")
                expanded[parts[i]] = stack
        missing = [i for i, key in enumerate(parts) if key not in expanded]
        if missing:
            raise ValueError(f"Missing material indices: {missing}")
        plan = expanded
    if isinstance(plan, dict):
        plan = {name: plan.get(entry, entry) if isinstance(entry, str) else entry for name, entry in plan.items()}
        for name, entry in plan.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("layers"), list):
                continue
            layers = []
            for layer in entry["layers"]:
                if isinstance(layer, dict) and isinstance(layer.get("params"), dict):
                    if layer.keys() & layer["params"].keys():
                        raise ValueError(f"Conflicting nested and flat parameters for {name}")
                    layer = {**{k: v for k, v in layer.items() if k != "params"}, **layer["params"]}
                layers.append(layer)
            plan[name] = {**entry, "layers": layers}
    validated = material_process.validate_authored_materials(plan, required_parts=parts)
    unknown = set(validated) - set(parts)
    if unknown:
        raise ValueError(f"Unknown surfaces {sorted(unknown)}. Use only the explicit IDs in parts.json.")
    studio_materials.collect_plan_proximity_requirements(validated, nodes=nodes)
    return validated


def surface_key(name, slot_count, material, address):
    label = (material.get("extras") or {}).get("studio_source_slot", material.get("name"))
    if not isinstance(name, str) or not name.strip() or (
            slot_count > 1 and (not isinstance(label, str) or not label.strip())):
        raise _binding_error(address)
    return (f"{name}:{label}" if slot_count > 1 else name), label


def optical(material):
    """An opaque geometry ID cannot verify the rendered optics of these materials."""
    return (material.get("alphaMode", "OPAQUE") != "OPAQUE"
            or "KHR_materials_transmission" in material.get("extensions", {}))


def _object_frames(doc, domains: dict) -> dict[str, Any]:
    """Measure the same whole-object frame as the bake, before any material has been specified."""
    import numpy as np

    from ...delivery_audit import _geometry, _instances

    frames = {}
    for i, node, world, _ in _instances(doc.gltf):
        name = node.get("name")
        if name in frames:
            raise _binding_error(f"nodes[{i}] duplicates {name!r}")
        # A slot can restrict the painted texels, but does not replace the object's local axes.
        batches = []
        for primitive in doc.gltf["meshes"][node["mesh"]]["primitives"]:
            if primitive.get("mode", 4) not in (4, 5, 6):
                raise _binding_error(f"nodes[{i}] contains a primitive without a triangle surface")
            points, faces = _geometry(doc, primitive, world)
            xyz = points[:, (0, 2, 1)].astype(np.float32)
            xyz[:, 1] *= -1  # glTF to Blender world, including the node's parents
            batches.append(xyz[faces])
        if not batches:
            raise _binding_error(f"nodes[{i}] has no mesh faces")
        positions = batches[0] if len(batches) == 1 else np.concatenate(batches)
        if not len(positions) or not np.isfinite(positions).all():
            raise _binding_error(f"nodes[{i}] has no finite surface")
        frame = studio_bakes.compute_part_principal_axes(positions, np.zeros(len(positions), np.int8), [name])[0]
        frames[name] = {
            "principalAxes": frame["axes"],
            "localOriginM": (np.asarray(frame["centroid"]) + np.asarray(frame["local_min"]) @ frame["axes"]).tolist(),
            "localSpanM": np.maximum(frame["local_span"], 1e-4).tolist(),
            "worldMinM": frame["world_min"],
            "worldMaxM": frame["world_max"],
        }
    owners = {row["node"] for row in domains.values()}
    if frames.keys() != owners:
        raise _binding_error(f"active scene objects {list(frames)} / material objects {sorted(owners)}")
    return frames


def _material_domains(source: Path, *, measure=False) -> dict[str, Any]:
    return _domains_of(_load_glb(source), measure=measure)


def _domains_of(doc, *, measure=False) -> dict[str, Any]:
    gltf = doc.gltf
    mats = gltf.get("materials", [])
    domains = {}
    seen = {}
    for i, node in enumerate(gltf.get("nodes", [])):
        if node.get("mesh") is None:
            continue
        name = node.get("name")
        prims = gltf["meshes"][node["mesh"]].get("primitives", [])
        slots = {p.get("material") for p in prims}
        for index, prim in enumerate(prims):
            slot = prim.get("material")
            material = mats[slot] if slot is not None else {}
            key, label = surface_key(name, len(slots), material, f"nodes[{i}].mesh → primitives[{index}].material")
            if key in seen and seen[key] != (i, slot):
                raise _binding_error(f"{key!r} → {seen[key]} / {(i, slot)}")
            seen[key] = (i, slot)
            domains.setdefault(key, {"node": name, "slot": label, "primitives": [],
                                     "optical": optical(material)})["primitives"].append(index)
    listing = {"parts": sorted(domains), "domains": domains}
    if measure:
        listing["objectFrames"] = _object_frames(doc, domains)
    return listing


def _binding_error(reason: str) -> Problem:
    return Problem(422, tr("材质与模型表面无法一一对应。请核对对象和材质槽的标识，再重新烘焙并检查。{reason}", reason=reason))


def _recipe_groups(parts, recipe):
    groups = {}
    if not recipe:
        return []
    changed = set(recipe) != set(parts)
    for index, part in enumerate(parts):
        if part not in recipe:
            continue
        entry = recipe[part]
        # A target name/tag can disappear even if this surface kept its name.
        if changed and any(studio_materials.proximity_targets(entry)):
            continue
        ident = json.dumps(entry, sort_keys=True, separators=(",", ":"))
        groups.setdefault(ident, {"indices": [], **entry})["indices"].append(index)
    return list(groups.values())


def _revise_recipe(raw, parts, groups, *, nodes=()):
    """Apply only explicit edits to a matching, previously authored palette."""
    if not {"edits", "additions"}.intersection(raw):
        return _check_recipe(raw, parts, nodes=nodes)
    edits, additions = raw.get("edits", []), raw.get("additions", [])
    if (not groups or not isinstance(edits, list) or not isinstance(additions, list)
            or not (edits or additions) or set(raw) - {"edits", "additions"}):
        raise ValueError("Expected edits or additions on the supplied palette or a complete new recipe")
    updated = [{**group, "layers": list(group["layers"])} for group in groups]
    seen = set()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"group", "layer", "set"}:
            raise ValueError("Each edit requires group, layer and set")
        g, i, patch = edit["group"], edit["layer"], edit["set"]
        if type(g) is not int or not 0 <= g < len(updated) or type(i) is not int or not 0 <= i < len(updated[g]["layers"]):
            raise ValueError("Unknown group or layer")
        layer = updated[g]["layers"][i]
        if ((g, i) in seen or not isinstance(patch, dict) or not patch or "type" in patch
                or not patch.keys() <= layer.keys() or all(layer[k] == v for k, v in patch.items())):
            raise ValueError("Modify existing parameters once per layer, without changing its type")
        updated[g]["layers"][i] = {**layer, **patch}
        seen.add((g, i))
    for item in additions:
        if not isinstance(item, dict):
            raise ValueError("Each addition must be a group or reference an existing group")
        if "copyGroup" in item:
            g = item["copyGroup"]
            if type(g) is not int or not 0 <= g < len(groups) or set(item) != {"indices", "copyGroup"}:
                raise ValueError("Invalid source group for added surfaces")
            item = {**updated[g], "indices": item["indices"]}
        updated.append(item)
    return _check_recipe({"groups": updated}, parts, nodes=nodes)


def _mat_instruction(state: dict[str, Any], parts: list[str]) -> str:
    comp = state.get("component") or {}
    lines = [
        f"Author the PBR material recipe of the 3D part `{component_id(state)}` ({part_label(state)}).",
        reference_guide(state),
        "Use the supplied references to write, for EVERY part listed in parts.json, a stack "
        "of layers taken from the vocabulary in vocabulary.json (layer types, mask sources, parameter ranges). "
        "Every required parameter of a layer must be given. No stack names, no wildcard '*'.",
        'A mask has either "source" from mask_sources or "op" from mask_ops. "all" covers the whole domain. '
        '"or" uses the maximum of its inputs, "and" multiplies them. Subtraction can zero the mask.',
        'Group identical surfaces. Return {"groups":[{"indices":[0,2],"layers":[...],"tags":[]},...]}. '
        'Use every zero-based part index exactly once. No repeated layer stacks or wildcard. '
        'A node:material key refers only to that surface. Use flat layer fields, never nest under params. '
        'Provide all fields required by the chosen operations. '
        'Base colour receives lighting and shadows in the renderer.',
        "near_part uses exact surface or object IDs in parts.json. near_material uses the exact tag of the "
        "declared surfaces. Case and punctuation are significant. For both masks the input to low/high is "
        "smoothstep(0,1,1-d/R), d = approximate 3D distance to the selected surfaces in metres, "
        "R = clamp(0.22 times the longest model dimension, 0.1, 1.8) metres. Proximity is 1 at contact, "
        "0 at R or farther. Sampling uses a 48³ grid over padded model bounds. "
        "normal_dir and all vectors in parts.json are in Blender world axes (glTF x,y,z becomes x,-z,y). "
        "objectFrames is keyed by object ID. objectOfSurface maps a part index to its object when the IDs differ. "
        "edge_band and height_gradient with space=part use axis i of that object's measured principalAxes. "
        "The normalized coordinate is dot(point - localOriginM, principalAxes[i]) / localSpanM[i]. "
        "These axes can have different directions and order on different objects, and can change after a shape edit. "
        "height_gradient with space=world uses the scene's world bounds. Its defaults are space=world and axis=2.",
        f"Material words from the plan: {comp.get('material') or 'none'}.",
    ]
    size = ((state.get("contract") or {}).get("bounds") or {}).get("sizeYUp")
    if size:
        lines.append(f"At the contracted dimensions R = {studio_bakes.proximity_span(max(size)):.6g} m.")
    if comp.get("details"):
        lines.append("Details to show: " + "; ".join(str(d) for d in comp["details"]))
    lines.append(
        "For optical transmission use a `transmission` layer with transmission > 0.1 "
        "and opacity > 0.05, otherwise it is exported as an opaque solid. Glow is an `emission` layer, not a colour."
    )
    if brief := modelling_brief(state):
        lines.append(brief)
    feedback = state.get("feedback")
    review = state.get("review") or {}
    if review.get("next") == "shape" and review.get("checklist"):
        # A single review can reject both the geometry and the finish. Geometry
        # has already been rebuilt by this point. Carry the remaining fixes.
        faults = _review_faults(review)
        if feedback == _feedback(faults, ["shape"]):
            feedback = _feedback(faults, ["mat"])
    if required := wishes({**state, "feedback": feedback}):
        lines.append(f"The last version was refused. Fix exactly this:\n{required}")
    return "\n".join(lines)


def _reuse_surface(state, parts, *, nodes=()):
    """Reuse authored parameters only for a verified shape-only correction.

    Maps still bake from the new geometry and undergo independent review.
    """
    previous = state.get("best") or {}
    review = previous.get("review") or {}
    checks = previous.get("checks") or {}
    recipe = previous.get("materials") or {}
    material_rows = [row for row in review.get("checklist") or [] if row.get("kind") == "mat"]
    if (not checks.get("ok") or not material_rows or any(row.get("present") != "yes" for row in material_rows)
            or not recipe or set(recipe) != set(parts) or review.get("issues")
            or (state.get("checks") or {}).get("next") == "mat"
            or (state.get("review") or {}).get("next") != "shape"):
        return None
    faults = _review_faults(review)
    if not faults or {row["fix"] for row in faults} != {"shape"} or state.get("feedback") != _feedback(faults, ["shape"]):
        return None
    try:
        return _check_recipe(recipe, parts, nodes=nodes)
    except ValueError:
        return None


def _finish_source(state: dict[str, Any]) -> Path | None:
    from . import part_views

    for source in (state.get("unwrapped"), _kept_shape(state)):
        if source and source.get("glbPath"):
            if "sha256" in source:
                return part_views.checked_mesh(component_id(state), source)
            return first_glb(source)
    return None


def _paint_evidence(state: dict, files: dict) -> str:
    from . import part_views, surface_map

    note, covered = "", set()
    refused = state.get("refused") or {}
    source = _faulty(state)
    if files.get("previous_lit.png") == Path((source.get("renders") or {}).get("lit") or ""):
        covered.add("lit")
    if prior := refused.get("inspection"):
        report = prior["report"]
        cid = component_id(state)
        part_views.checked_mesh(cid, prior)
        part_views.checked_report(cid, {"sheet": state["sheet"], "part": prior}, report)
        if report["featureSha256"] != part_views.observation_key(state, prior, report):
            raise part_views._missing(cid)
        same = True
    elif state.get("comparison"):
        report = part_views.previous_report(state)
        same = not refused
    else:
        return add_faulty(state, files, covered=covered)
    files["comparison.png"] = Path(report["comparison"])
    note = ("\ncomparison.png is the earlier version inspected for this request. Each row shows the "
            "reference and the previous GLB in the viewer's studio in the labelled view. The other "
            "columns are diagnostic passes, not the final appearance. The current geometry may have changed.")
    if data := report.get("surfaceReadings"):
        files["surface_readings.json"] = Path(data["path"])
        note += "\nsurface_readings.json " + surface_map.READINGS
    if same:
        covered.update(f"{view}_{mode}" for view in report["views"] for mode in ("clay", "color"))
    return note + add_faulty(state, files, covered=covered)


def mat(state: dict[str, Any]) -> dict[str, Any]:
    from . import source_uv

    ctx: Any = gates.context()
    source = _finish_source(state)
    checks = {**(state.get("checks") or {}), "next": None}
    if source is None:
        return {"materials": None, "checks": checks}
    doc = _load_glb(source)
    listing = _domains_of(doc, measure=True)
    uv_info, proof = (source_uv.proposal(ctx, state, doc, _atlas_size(state))
                      if state.get("sourceUVReview") else ({}, None))
    del doc
    parts = listing["parts"]
    nodes = {i: listing["domains"][key]["node"] for i, key in enumerate(parts) if listing["domains"][key]["node"] != key}
    out = ctx.new_dir()
    approved = _reuse_surface(state, parts, nodes=nodes.values())
    if approved:
        ctx.log("Reusing reviewed surface parameters for the same domains. Re-baking geometry maps.")
        (out / "materials.json").write_text(json.dumps(approved, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"materials": approved, "checks": checks, "textured": {}}
    parts_file = out / "parts.json"
    parts_file.write_text(json.dumps({"parts": dict(enumerate(parts)), "objectOfSurface": nodes,
                                      **({"uv": uv_info} if uv_info else {}),
                                      "objectFrames": listing["objectFrames"]},
                                     ensure_ascii=False), encoding="utf-8")
    files = {"parts.json": parts_file, "vocabulary.json": material_process.MATERIALS_JSON, **reference_files(state)}
    instruction = _mat_instruction(state, parts)
    if uv_info:
        instruction += source_uv.INSTRUCTION
    prior = (state.get("refused") or {}).get("finish") or state.get("best") or state.get("previous") or {}
    groups = _recipe_groups(parts, prior.get("materials")) if wishes(state) else []
    if groups:
        palette = out / "palette.json"
        covered = {i for group in groups for i in group["indices"]}
        missing = [i for i in range(len(parts)) if i not in covered]
        palette.write_text(json.dumps({"groups": groups, "unassigned": missing}, ensure_ascii=False), encoding="utf-8")
        files["palette.json"] = palette
        lit = (prior.get("renders") or {}).get("lit")
        if lit and Path(lit).is_file():
            files["previous_lit.png"] = Path(lit)
        stats = (prior.get("checks") or {}).get("surfaceCoverage")
        if stats:
            report = out / "previous_masks.json"
            report.write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
            files["previous_masks.json"] = report
            instruction += (
                "\nprevious_masks.json measures the preceding bake, by exact surface ID. Each layerCoverage entry "
                "is in authored order. activeTexels counts nonzero weights, meanWeight and maxWeight include "
                "opacity and any pattern modulation. These are weights before subsequent layers, over the "
                "complete UV domain including unseen faces. medianBaseColor is the resulting unlit sRGB median. "
                "proximity gives the normalized input field's 10th, 50th and 90th percentiles before low/high. "
                "bakedFrames, when present, are measured on that earlier bake. The current geometry is in parts.json."
            )
        instruction += (
            '\nFor this revision prefer a short delta on palette.json instead of repeating groups. '
            'Return {"edits":[{"group":0,"layer":0,"set":{"roughness":0.4}}]} using zero-based indices. '
            'Edit only existing fields, once per layer. Each edit affects all surfaces in its group. '
            'If existing group membership or layer types must change, return the complete groups as above.'
        )
        if missing:
            instruction += (
                '\nFor a delta also assign EVERY unassigned index exactly once via "additions". '
                'Use a new group with indices and layers or {"indices":[3],"copyGroup":0} to reuse '
                'a matching group after edits. Omit edits if only adding surfaces. Check original '
                'materials against the concept and feedback before retaining them.'
            )
    instruction += _paint_evidence(state, files) + inputs.add_to_question(ctx.store, state.get("pictures"), files)
    def read(raw):
        body, selection = source_uv.choose(raw, proof, parts)
        return _revise_recipe(body, parts, groups, nodes=nodes.values()), selection

    recipe, selection = ai.ask(ctx, instruction, read, files=files, agent=True).value
    (out / "materials.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"materials": recipe, "checks": checks, "textured": {},
            **({"sourceUVChoice": selection} if selection else {})}


def review_mat(state: dict[str, Any]) -> InterruptRequest:
    recipe = state.get("materials") or {}
    text = tr("为 {n} 个部件写了材质：{names}", n=len(recipe), names="、".join(sorted(recipe)[:8]))
    if state.get("sourceUVChoice"):
        text += " " + tr("本次将按选定原稿重新展开 UV，再烘焙贴图。")
    return request(
        state, tr("材质配方"), text, [], approve_redo_abort(), kind="form_confirm", data={"materials": recipe}
    )


def apply_mat(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {}
    return {
        **({"sourceUVChoice": {}} if state.get("sourceUVChoice") else {}),
        "feedback": decision.get("note") or "",
        "refused": {"attempts": attempt_of(state), "renders": {}},  # nothing was drawn of it yet
        "attempt": attempt_of(state) + 1,
        "checks": {**(state.get("checks") or {}), "next": "mat"},
    }


def route_mat(state: dict[str, Any]) -> str | None:
    if (state.get("checks") or {}).get("next") == "mat":
        return "mat"
    return "uv" if state.get("sourceUVChoice") else None


# ---------------------------------------------------------------- maps


def _budget(state: dict[str, Any]) -> dict[str, Any]:
    budget = (state.get("contract") or {}).get("budget") or {}
    platform = str(state.get("platform") or budget.get("platform") or "pc").strip().lower()
    if platform not in deliver.VALID_PLATFORMS:
        raise Problem(422, tr("不支持的目标平台：{platform}（可选 pc / mobile）", platform=platform))
    data = deliver.load_game_budgets()
    texel_density = int(budget.get("texelDensity") or (data.get("texelDensity") or {})[platform])
    raw_cap = budget.get("textureBudgetPx")
    if raw_cap is None:
        category = budget.get("category") or (state.get("budget") or {}).get("category")
        raw_cap = deliver.resolve_budget(category, platform)["texMax"]
    cap = int(raw_cap)
    return {"texelDensity": texel_density, "texMax": max(256, min(cap, 4096))}


def _domain_metrics(frames, report: dict, recipe: dict, crop: Path) -> dict[str, Any]:
    """Register the projected component extent to its crop. Measure only visible domain interiors."""
    import numpy as np
    from PIL import Image

    ids, rgb = frames["ids"], frames["rgb"]
    domains = report["domains"]
    if len(set(domains)) != len(domains) or set(domains) != set(recipe):
        raise _binding_error(f"GLB {domains!r} / materials {list(recipe)!r}")
    if (ids.ndim != 2 or rgb.shape != (*ids.shape, 4) or not np.issubdtype(ids.dtype, np.integer)
            or np.any((ids < 0) | (ids > len(domains)))):
        raise _binding_error("domains.npz → ids / rgb")
    y, x = np.nonzero(ids > 0)
    if not len(x):
        return {"passed": False, "skipped": "no visible material domains", "coverage": 0.0,
                "unmeasured": {key: "hidden or too small" for key in domains}}
    box = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    with Image.open(crop) as im:
        ref = np.asarray(im.convert("RGBA").resize(ids[box].shape[::-1], Image.Resampling.LANCZOS))
    max_alpha = 255 if rgb.dtype == np.uint8 else 1
    visible = (rgb[box][:, :, 3] > 0.95 * max_alpha) & (ref[:, :, 3] > 127)
    parts, failed, skipped = {}, [], {}
    measured = 0
    for i, key in enumerate(domains, 1):
        if key in report.get("optical", ()):
            skipped[key] = "optical surface needs a viewer inspection"
            continue
        mask = (ids[box] == i) & visible
        pixels = int(mask.sum())
        if pixels < 16:
            skipped[key] = "hidden or too small"
            continue
        entry = recipe[key]
        result = material_process.check_part_against_crop(
            key, rgb[box], ref, rendered_mask=mask, crop_mask=mask, authored_stack=entry,
            unlit_base_rgb=frames["base"][box] if "base" in frames else None,
            emission_rgb=frames["emission"][box] if "emission" in frames else None,
            emissive_strength=report.get("strength", {}).get(key),
            intended_difference=entry.get("intended_difference"),
        )
        parts[key] = {**result, "pixels": pixels}
        measured += pixels
        if not result["passed"]:
            failed.append(result)
    untextured = report.get("untexturedParts", [])
    return {"passed": bool(parts) and not failed and not untextured and not skipped,
            "parts": parts, "failedParts": failed, "untexturedParts": untextured,
            "coverage": measured / len(x), "unmeasured": skipped}


def _concept_check(state: dict[str, Any], glb: Path, recipe: dict[str, Any], out: Path, store: Any = None) -> dict[str, Any]:
    """Use a common object/slot ID frame for multi-domain references, never independent best-angle crops."""
    crop = (state.get("component") or {}).get("cropPath")
    if not crop or not Path(crop).is_file():
        return {"skipped": "no concept crop"}
    listing = _material_domains(glb)
    parts = listing["parts"]
    optics = {key for key, row in listing["domains"].items() if row["optical"]}
    camera = (state.get("contract") or {}).get("conceptCameraDir")
    if len(parts) != 1 or set(recipe) != set(parts) or optics:  # a single opaque domain has its own crop protocol
        import numpy as np
        folder = out / "concept_check"
        folder.mkdir(parents=True, exist_ok=True)
        opts = {"mode": "concept_domains", "conceptCameraDir": camera or [0, -1, 0.5]}
        material_process.render_lights(glb, folder, opts, what=tr("单件检查"), store=store)
        report = json.loads((folder / "light_check.json").read_text(encoding="utf-8"))
        report["optical"] = optics
        with np.load(folder / "domains.npz", allow_pickle=False) as archive:
            gate = _domain_metrics(dict(archive), report, recipe, Path(crop))
        # Matching a view vector and two rectangles does not register individual
        # pixels. The concept crop can contain neighbours and occluders. A
        # projected mesh ID is not a segmentation mask of the original photo.
        gate["registration"] = "extent_only"
        if not camera:
            gate.update(approximateView=True, passed=False)
        (folder / "authoring_check.json").write_text(json.dumps(gate, ensure_ascii=False), encoding="utf-8")
        return gate
    gate = material_process.run_part_concept_check(
        glb,
        recipe,
        {parts[0]: crop},
        out / "concept_check",
        concept_camera_dir=camera,
        store=store,
    )
    if not gate.get("parts"):
        gate.update(passed=False, skipped="part not visible in calibrated views")
    return gate


def _bake_budget(state: dict[str, Any]) -> dict[str, Any]:
    budget = _budget(state)
    report = (state.get("unwrapped") or {}).get("report") or {}
    unwrap = report.get("unwrap") or {}
    size = report.get("atlasSize")
    # blender_unwrap packs all unique meshes together. Repartitioning the same
    # coordinates across four textures cannot increase texel density. Imported
    # UV sets can legitimately overlap in different textures, leave those alone.
    if (unwrap.get("repacked") or "flatIslands" in unwrap) and type(size) is int and 256 <= size <= budget["texMax"]:
        budget["atlasSize"] = size
    return budget


def maps(state: dict[str, Any]) -> dict[str, Any]:
    ctx: Any = gates.context()
    source = _finish_source(state)
    recipe = state.get("materials") or (state.get("previous") or {}).get("materials")
    if source is None or not recipe:
        return {"textured": {}}
    out = ctx.new_dir()
    target, meta = out / "textured.glb", out / "material_meta.json"
    options = {"budget": _bake_budget(state), "materials": recipe, "autoUnwrap": False}
    failed = _run_blender(ctx, "blender_material_process.py", [source, target, meta, json.dumps(options)], cwd=out,
                          what=tr("生成贴图"), writes=[target, meta], limit="wait.blender_bake")
    if failed:
        return {"textured": _or_stop(state, failed)}
    if proof := ((state.get("unwrapped") or {}).get("report") or {}).get("sourceReplay"):
        from . import source_uv

        source_uv.verify(target, proof, recipe)
    return {
        "textured": {
            "glbPath": str(target),
            "meta": json.loads(meta.read_text(encoding="utf-8")),
            "concept": _concept_check(state, target, recipe, out, ctx.store),
        }
    }


def review_maps(state: dict[str, Any]) -> InterruptRequest:
    textured = state.get("textured") or {}
    text = textured.get("error") or tr("贴图已按配方生成。")
    return request(state, tr("生成贴图"), str(text), [], approve_abort(), kind="form_confirm")


# ---------------------------------------------------------------- partcheck


def fault(fault_id: str, text: str, fix: str, severity: str = "error") -> dict[str, str]:
    return {"id": fault_id, "text": text, "fix": fix, "severity": severity}


def _translucent_parts(recipe: dict[str, Any] | None) -> set[str]:
    found = set()
    for name, entry in (recipe or {}).items():
        for layer in entry.get("layers") or []:
            if (
                layer.get("type") == "transmission"
                and float(layer.get("opacity", 1)) > 0.05
                and float(layer.get("transmission", 0)) > 0.1
            ):
                found.add(name)
    return found


def _lost_translucency(glb: Path, recipe: dict[str, Any] | None) -> list[str]:
    """Parts whose recipe is translucent but whose exported material is an opaque solid."""
    wanted = _translucent_parts(recipe)
    if not wanted:
        return []
    gltf = _load_glb(glb).gltf
    materials, meshes = gltf.get("materials") or [], gltf.get("meshes") or []
    preserved = set()
    for index, node in enumerate(gltf.get("nodes") or []):
        name = str(node.get("name") or f"node_{index}")
        if node.get("mesh") is None:
            continue
        for prim in meshes[node["mesh"]].get("primitives", []):
            material = materials[prim["material"]] if prim.get("material") is not None else {}
            transmission = (material.get("extensions") or {}).get("KHR_materials_transmission") or {}
            if (
                float(transmission.get("transmissionFactor", 0)) > 0
                or material.get("alphaMode") in ("BLEND", "MASK")
            ):
                slot = str(material.get("name", ""))
                source = (material.get("extras") or {}).get("studio_source_slot", slot)
                preserved.update((name, f"{name}:{source}"))
    return sorted(wanted - preserved)


def _uv_faults(glb: Path) -> list[dict[str, str]]:
    try:
        report = check_uvs(glb)
    except (Problem, ValueError) as exc:
        return [fault("uv", tr("UV 无法检查：{reason}", reason=str(exc)), "uv")]
    return [
        fault("uv", tr("UV 不合格：{detail}", detail=row["detail"]), "uv")
        for row in report.get("checks") or []
        if row["name"] in _UV_BLOCKING and not row["passed"]
    ]


def _scale_faults(res: dict[str, Any]) -> list[dict[str, str]]:
    actual, target = res.get("actualSize"), res.get("targetSize")
    if not actual or not target or min(target) <= 0:
        return []
    ratio = max(actual) / max(target)
    if 0.5 <= ratio <= 2.0:
        return []
    return [
        fault(
            "scale",
            tr("模型最长边是契约的 {ratio} 倍，尺寸单位不对，请按契约的米制尺寸重做", ratio=round(ratio, 2)),
            "shape",
        )
    ]


def _name_faults(parts: list[str]) -> list[dict[str, str]]:
    bad = [name for name in parts if _DEFAULT_NAME.match(name)]
    if not bad:
        return []
    return [
        fault("names", tr("部件没有起名字（{names}），请给每个部件一个有意义的名称", names="、".join(bad[:6])), "shape")
    ]


def _step_faults(ctx: Any, state: dict[str, Any], glb: Path, out: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    contract = {**(state.get("contract") or {}), "id": component_id(state), "label": part_label(state)}
    sheet = state.get("sheet") or {}
    if sheet.get("baseline"):
        # The old geometry is a baseline. Its deliberate changes are checked against the current request in wait_views.
        contract.pop("sourceSheetPath", None)
    elif sheet.get("path"):
        contract["sourceSheetPath"] = sheet["path"]
    shared: dict[str, Any] = {
        "store": ctx.store,
        "contract": contract,
        "master_path": glb,
        "out_dir": out,
        "config": {"requireMaterials": True, "topOrientation": "x_horiz",
                   "extraViews": sheet_camera.extra_angles(list(sheet.get("extraViews", {})))},
    }
    faults: list[dict[str, str]] = []
    steps: dict[str, Any] = {}
    for check, fix in ((component_checks.shape_check, "shape"), (component_checks.topology_scale_check, "shape"),
                       (component_checks.uv_material_check, "mat")):
        name = check.__name__
        try:
            if check is component_checks.shape_check:
                with procs.span("render"):
                    result = check(shared)
            else:
                result = check(shared)
        except Problem as exc:
            return [fault(name, tr("模型文件无法检查：{reason}", reason=str(exc)), "shape")], steps
        steps[name] = result
        faults += [fault(name, text, "uv" if text in (result.get("uvIssues") or ()) else fix)
                   for text in result.get("issues") or []]
        faults += [fault(name, text, fix, "warning") for text in result.get("warnings") or []]
    faults += _scale_faults(steps["topology_scale_check"])
    faults += _name_faults(glb_summary(glb)["parts"])
    return faults, steps


def _flat_renders(steps: dict[str, Any], out: Path) -> dict[str, str]:
    views = (steps.get("shape_check") or {}).get("inspectionRenders") or {}
    flat = {}
    for view in sorted(views, key=lambda v: _VIEW_ORDER.index(v) if v in _VIEW_ORDER else 99):
        for kind, name in views[view].items():
            flat[f"{view}_{kind}"] = str(out / name)
    return flat


def _program_score(faults: list[dict[str, str]]) -> float:
    errors = sum(f["severity"] == "error" for f in faults)
    # An unregistered crop is one uncertain measurement, independent of how
    # many decorative meshes it intersects. Keep every observation in faults.
    warnings = [f for f in faults if f["severity"] != "error"]
    uncertain = sum(f["id"] == "concept" for f in warnings)
    return round(max(0.0, 10.0 - 3.0 * errors - 0.5 * (len(warnings) - max(0, uncertain - 1))), 2)


def _inactive_effects(state: dict[str, Any]) -> dict[str, list[str]]:
    """Require positive atlas coverage and explicit evidence across every matching set."""
    meta = (state.get("textured") or {}).get("meta") or {}
    recipe = state.get("materials") or {}
    inactive = {}
    for name, part in recipe.items():
        layers = [layer for layer in part.get("layers") or [] if float(layer.get("opacity", 1)) > 0.05]
        rows = [(ts.get("partMeta") or {}).get(name) for ts in meta.get("textureSets") or []]
        rows = [row for row in rows if row and row.get("texels", 0) > 0]
        if not rows:
            continue
        for kind, flag, param, threshold in (
            ("emission", "usesEmission", "strength", 1e-5),
            ("transmission", "usesTransmission", "transmission", 0.1),
        ):
            if (any(layer.get("type") == kind and float(layer.get(param, 0)) > threshold for layer in layers)
                    and all(row.get(flag) is False for row in rows)):
                inactive.setdefault(name, []).append(kind)
    return inactive


def _earlier_faults(state: dict[str, Any]) -> list[dict[str, str]]:
    faults = []
    for key, fix in (("shape", "shape"), ("unwrapped", "uv"), ("textured", "mat")):
        error = (state.get(key) or {}).get("error")
        if error:
            if state[key].get("code") == "UV_INVALID":
                fix = "uv"
            # `_run_blender` already names the action, a modelling session gives only the reason.
            faults.append(fault(key, f"{tr('建外形失败')}：{error}" if key == "shape" else error, fix))
    concept = (state.get("textured") or {}).get("concept") or {}
    if concept.get("skipped") or concept.get("unmeasured") or concept.get("approximateView"):
        reason = concept.get("skipped") or concept.get("unmeasured") or "approximate view"
        faults.append(fault("concept_missing", tr("部分材质未能校准：{reason}", reason=str(reason)), "mat", "warning"))
    uncertain = concept.get("registration") == "extent_only" or concept.get("approximateView")
    for row in concept.get("failedParts") or []:
        de = (row.get("metrics") or {}).get("deltaE")
        faults.append(
            fault("concept", tr("{part} 的颜色或纹理和概念图对不上（色差 {de}）", part=row.get("part"), de=de), "mat",
                  "warning" if uncertain else "error")
        )
    return faults


def partcheck(state: dict[str, Any]) -> dict[str, Any]:
    ctx: Any = gates.context()
    out = ctx.new_dir()
    glb = final_glb(state)
    faults = _earlier_faults(state)
    steps: dict[str, Any] = {}
    renders: dict[str, str] = {}
    if glb is None:
        faults.append(fault("no_model", tr("没有可用的模型文件"), "shape"))
    else:
        checked = out / "checked.glb"  # the inspection renders are written next to the model they look at
        shutil.copyfile(glb, checked)
        found, steps = _step_faults(ctx, state, checked, out)
        faults += found + _uv_faults(glb)
        renders = _flat_renders(steps, out)
        # Reuse the exact Cycles calibration frame. Static colour passes do
        # not simulate metallic highlights, emissive strength or transmission.
        lit = glb.parent / "concept_check" / "lit.png"
        if (state.get("textured") or {}).get("glbPath") == str(glb) and lit.is_file():
            renders = {"lit": str(lit), **renders}
        lost = _lost_translucency(glb, state.get("materials") or (state.get("previous") or {}).get("materials"))
        inactive = _inactive_effects(state)
        for name, effects in inactive.items():
            faults.append(fault("inactive_layer", tr(
                "{name} 有贴图像素，但 {layers} 图层未生效。请检查遮罩目标、阈值和相减范围。",
                name=name, layers="、".join(effects)), "mat"))
        lost = [name for name in lost if "transmission" not in inactive.get(name, [])]
        if lost:
            faults.append(
                fault("translucency", tr("{names} 应该是半透明的，导出后变成了实心", names="、".join(lost)), "mat")
            )
    errors = [f for f in faults if f["severity"] == "error"]
    checks = {
        "ok": not errors,
        "score": _program_score(faults),
        "faults": faults,
        "steps": steps,
        "concept": (state.get("textured") or {}).get("concept"),
        "next": None,
        "glbPath": str(glb) if glb else None,
        "issues": [f["text"] for f in errors],
        "warnings": [f["text"] for f in faults if f["severity"] != "error"],
    }
    coverage = []
    meta = (state.get("textured") or {}).get("meta") or {}
    measurements = meta.get("partMeasurements") or {}
    for atlas in meta.get("textureSets") or []:
        domains = {key: {name: row[name] for name in ("texels", "medianBaseColor", "layerCoverage", "proximity")}
                   for key, row in (atlas.get("partMeta") or {}).items() if row.get("layerCoverage")}
        if domains:
            entry = {"atlas": atlas["index"], "proximityFalloffM": atlas["proximityFalloffM"], "surfaces": domains}
            measured = {key: {"principalAxes": row["principalAxes"], "localSpanM": row["localSpanM"]}
                        for key in atlas.get("parts") or []
                        if (row := measurements.get(key)) and row.get("principalAxes") and row.get("localSpanM")}
            if measured:
                entry["bakedFrames"] = measured
            coverage.append(entry)
    if coverage:
        checks["surfaceCoverage"] = coverage
    return {"checks": checks, "renders": renders}


def review_partcheck(state: dict[str, Any]) -> InterruptRequest:
    checks = state.get("checks") or {}
    summary = "\n".join(checks.get("issues") or []) or tr("程序检查全部通过。")
    options = [
        {"action": "approve", "label": tr("接受这一版"), "style": "primary"},
        {"action": "revise", "label": tr("按检查结果返工"), "style": "secondary"},
        {"action": "fallback", "label": tr("换一种方式重建"), "style": "secondary"},
        {"action": "abort", "label": tr("停止"), "style": "danger"},
    ]
    return request(
        state,
        tr("单件检查"),
        summary,
        images(state.get("renders")),
        options,
        data={"score": checks.get("score"), "faults": checks.get("faults")},
    )


# ---------------------------------------------------------------- best version and rework


def _total(part: dict[str, Any]) -> float:
    program = float((part.get("checks") or {}).get("score", 0))
    review = part.get("review") or {}
    return 0.4 * program + 0.6 * float(review["score"]) if "score" in review else program


def _rank(part: dict[str, Any]) -> tuple[bool, bool, bool, float, int]:
    # Never replace a technically sound mesh by a rejected UV/material bake
    # simply because the failed candidate has not reached visual review.
    passes = (part.get("checks") or {}).get("ok") is not False
    accepted = (part.get("review") or {}).get("accept")
    return (passes, accepted is True, accepted is not False, _total(part), int(part.get("attempts") or 0))


def promote(best: dict[str, Any] | None, candidate: dict[str, Any], *, reviewed: bool = False) -> dict[str, Any]:
    """The version a person accepted last on top, else the best scoring one; the others stay in `others` (at most 3) so that
    a later, worse attempt can never throw away a better earlier one."""
    pool = [{k: v for k, v in best.items() if k != "others"}, *best.get("others", [])] if best else []
    if candidate.get("accepted"):
        pool = [{**p, "accepted": False} for p in pool]
    pool = [p for p in pool if p.get("attempts") != candidate.get("attempts")] + [candidate]
    # Before inspection an unreviewed attempt deserves a look. After
    # inspection it cannot displace the very mesh that received the review.
    # Keep the other attempts for diagnostics and later manual comparison.
    def rank(part):
        assessed = (part.get("review") or {}).get("accept") is not None
        return (part.get("accepted") is True, assessed if reviewed else True, *_rank(part))

    pool.sort(key=rank, reverse=True)
    return {**pool[0], "others": pool[1:4]}


def candidate_part(state: dict[str, Any]) -> dict[str, Any] | None:
    glb = final_glb(state)
    if glb is None:
        return None
    shape = state.get("shape") or _kept_shape(state) or {}
    uv = _finish_source(state)
    return {
        "glbPath": str(glb),
        "sha256": file_digest(glb),
        **({"finishInput": {"glbPath": str(uv), "sha256": file_digest(uv)}} if uv else {}),
        "scriptPath": shape.get("scriptPath"),
        **({"scriptSha256": shape["scriptSha256"]} if "scriptSha256" in shape else {}),
        **({"selectedBuild": shape["selectedBuild"]} if "selectedBuild" in shape else {}),
        "materials": state.get("materials") or (state.get("previous") or {}).get("materials"),
        "checks": state.get("checks") or {},
        "renders": state.get("renders") or {},
        "backend": state.get("backend"),
        "attempts": attempt_of(state),
        "singlePath": state.get("singlePath") or (str(picture) if (picture := earlier_picture(state)) else None),
    }


def _by_person(decision: ResumeDecision, action: str) -> bool:
    return decision.get("action") == action and decision.get("sourceChannel") != "autopilot"


def _locked(state: dict[str, Any]) -> bool:
    """An edit that started at uv / mat / maps never touches the geometry."""
    return state.get("start") in ("uv", "mat", "maps")


def _max_rework() -> int:
    return int(gates.context().policy()["maxRework"])


def _can_switch(state: dict[str, Any]) -> bool:
    choice = (state.get("component") or {}).get("backendChoice") or {}
    tried, backend = list(state.get("tried") or []), state.get("backend")
    if choice.get("by") in ("user", "request") or tried.count(backend) < 2:
        return False
    return any(b != backend and tried.count(b) < 2 for b in choice.get("available") or [])


def _targets(faults: list[dict[str, str]], state: dict[str, Any]) -> list[str]:
    fixes = {f["fix"] for f in faults if f["severity"] == "error"}
    return [t for t in ("shape", "uv", "mat") if t in fixes and not (t == "shape" and _locked(state))]


def _feedback(faults: list[dict[str, str]], targets: list[str]) -> str:
    return "\n".join(f"- {f['text']}" for f in faults if f["severity"] == "error" and f["fix"] in targets)


def _wipe(goto: str) -> dict[str, Any]:
    if goto == "uv":
        return {"unwrapped": {}, "textured": {}, "review": {}}
    if goto == "mat":
        return {"materials": None, "textured": {}, "review": {}}
    return {"shape": {}, "unwrapped": {}, "materials": None, "textured": {}, "review": {}, "singlePath": None}


def _reviewed_finish(state: dict[str, Any], seen: dict, update: dict) -> None:
    """The inspected part can be an earlier version. Keep its geometry, UVs and recipe together."""
    from . import build_session, part_views

    cid = component_id(state)
    part_views.checked_mesh(cid, seen)
    if "selectedBuild" in seen or "scriptSha256" in seen:
        build_session.script_digest(seen, cid=cid)
    # Earlier checkpoints only stored the reviewed GLB. Like a finish-only edit, use its own UVs.
    uv = seen.get("finishInput", {k: seen[k] for k in ("glbPath", "sha256")})
    part_views.checked_mesh(cid, uv)
    live = state.get("unwrapped") or {}
    same = seen.get("attempts") == attempt_of(state) and live.get("glbPath") == uv["glbPath"]
    update["unwrapped"] = {**(live if same else {}), **uv}
    if not same:
        update["shape"] = {k: seen[k] for k in ("glbPath", "sha256", "scriptPath", "scriptSha256", "selectedBuild")
                           if k in seen}
    update["refused"]["finish"] = {
        "materials": seen.get("materials"), "renders": seen.get("renders"),
        "checks": {"surfaceCoverage": (seen.get("checks") or {}).get("surfaceCoverage")},
    }


def prepare_rework(state: dict[str, Any], goto: str, feedback: str, marker_key: str) -> dict[str, Any]:
    """State update that sends the part back to `goto`; `marker_key` ("checks" or "review") carries the route."""
    seen = state.get("best") if marker_key == "review" else {"attempts": attempt_of(state), "renders": state.get("renders")}
    update: dict[str, Any] = {"attempt": attempt_of(state) + 1, "feedback": feedback, **_wipe(goto),
                              "refused": {key: (seen or {}).get(key) for key in ("attempts", "renders")}}
    update[marker_key] = {**(state.get(marker_key) or {}), "next": goto}
    if marker_key == "review" and (seen or {}).get("declinedReview"):
        update["refused"]["inspection"] = {
            "glbPath": seen["glbPath"], "sha256": seen["sha256"], "renders": seen["renders"],
            "checks": {"ok": seen["checks"]["ok"]}, "review": state["review"], "report": seen["declinedReview"],
        }
    if marker_key == "review" and goto == "mat":
        _reviewed_finish(state, seen or {}, update)
    if goto == "choose":
        comp = state.get("component") or {}
        update["component"] = {**comp, "backendChoice": {**(comp.get("backendChoice") or {}), "switch": True}}
    return update


def judge_partcheck(state: dict[str, Any]) -> ResumeDecision:
    checks = state.get("checks") or {}
    targets = _targets(checks.get("faults") or [], state)
    if checks.get("ok") or not targets or attempt_of(state) - 1 >= _max_rework():
        return {"action": "approve"}
    if "shape" in targets and _can_switch(state):
        return {"action": "fallback", "note": _feedback(checks["faults"], ["shape"]), "formValues": {"goto": "choose"}}
    return {"action": "revise", "note": _feedback(checks["faults"], targets[:1]), "formValues": {"goto": targets[0]}}


def _remaining_doubt(ctx: Any, state: dict[str, Any], best: dict[str, Any], texts: list[str], node: str) -> None:
    label, issues = part_label(state), "；".join(texts)
    ctx.doubt(
        {
            "componentId": component_id(state),
            "tried": attempt_of(state),
            "nodeId": node,
            "what": tr("{label} 仍有问题：{issues}。这是你接受的一版。", label=label, issues=issues) if best.get("accepted") else tr(
                "{label} 返工 {n} 次后仍有问题：{issues}。保留了得分最高的一版，请过目。",
                label=label,
                n=attempt_of(state) - 1,
                issues=issues,
            ),
        }
    )


def _goto(state: dict[str, Any], decision: ResumeDecision) -> str | None:
    """The step a decision on the part check sends the part back to; None when the part is kept."""
    if decision.get("action") not in ("revise", "fallback"):
        return None
    goto = (decision.get("formValues") or {}).get("goto")
    if decision["action"] == "fallback":
        goto = "choose"
    elif goto is None:
        goto = (_targets((state.get("checks") or {}).get("faults") or [], state) or [None])[0]
    if goto not in ("shape", "uv", "mat", "choose") or (goto in ("shape", "choose") and _locked(state)):
        return None
    return goto


def validate_partcheck(decision: ResumeDecision, state: dict[str, Any]) -> None:
    if (decision.get("action") != "abort" and _goto(state, decision) is None
            and not state.get("best") and final_glb(state) is None):
        raise Problem(422, tr("这个零件还没有建成，没有可以接受的模型。请选择返工，或者停止"), code="WORKFLOW_PART_NOT_BUILT")


def apply_partcheck(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    ctx: Any = gates.context()
    checks = state.get("checks") or {}
    candidate = candidate_part(state)
    update: dict[str, Any] = {}
    if candidate is not None:
        if _by_person(decision, "approve"):
            candidate["accepted"] = True
        update["best"] = promote(state.get("best"), candidate)
    goto = _goto(state, decision)
    if goto is not None:
        note = gates.in_words(decision) or _feedback(checks.get("faults") or [], [goto])
        return {**update, **prepare_rework(state, goto, note, "checks")}
    validate_partcheck(decision, state)
    best = update.get("best") or state.get("best") or {}
    if best.get("accepted"):
        checks = best["checks"]  # of the version that is used, and not of a rework after it
    if not checks.get("ok"):
        _remaining_doubt(ctx, state, best, checks.get("issues") or [], "partcheck")
    return update


def route_partcheck(state: dict[str, Any]) -> str | None:
    goto = (state.get("checks") or {}).get("next")
    if goto == "shape":
        return "shape" if (state.get("backend") or "blender") == "blender" else "ready"
    return goto if goto in ("uv", "mat", "choose") else None


# ---------------------------------------------------------------- partreview


def _checklist(state: dict[str, Any]) -> list[dict[str, str]]:
    comp = state.get("component") or {}
    items = [
        {"id": f"d{i + 1}", "text": str(text), "kind": "shape"} for i, text in enumerate(comp.get("details") or [])
    ]
    if not items:
        items.append({"id": "d1", "text": str(comp.get("description") or part_label(state)), "kind": "shape"})
    if comp.get("material"):
        items.append({"id": "m1", "text": f"surface looks like: {comp['material']}", "kind": "mat"})
    best = state.get("best") or {}
    check = (best.get("checks") or state.get("checks") or {}).get("concept") or {}
    measured = check.get("parts") or {}
    concerns = dict(check.get("unmeasured") or {})
    if check.get("registration") == "extent_only" or check.get("approximateView"):
        for row in check.get("failedParts") or []:
            concerns[row["part"]] = "difference in approximate registration"
    # An older single-surface report can omit surfaces from the same calibrated image. Do not assume that
    # a positive metric for one of them transfers to any other surface (or to a hidden face).
    if check:
        for key in (best.get("materials") or state.get("materials") or {}):
            if key not in measured:
                concerns.setdefault(key, "no calibrated sample")
    for index, (key, reason) in enumerate(sorted(concerns.items()), 1):
        items.append({"id": f"surface_{index}", "kind": "mat", "surface": key, "text": (
            f"Surface {key!r} ({reason}): does its visible colour, finish and transparency match the design? "
            "Only crop bounds are aligned. Neighbours, occlusions and shadows can affect the measurement. "
            "Use visible evidence on this surface. If it cannot be distinguished, mark it uncertain."
        )})
    return items


def _check_review(raw: dict[str, Any], checklist: list[dict[str, str]]) -> dict[str, Any]:
    rows = raw.get("checklist")
    if not isinstance(rows, list):
        raise ValueError('"checklist" must be a list with one entry {"id", "present", "note"} per checklist item')
    answers = {str(r.get("id")): r for r in rows if isinstance(r, dict)}
    if len(answers) != len(rows) or set(answers) - {item["id"] for item in checklist}:
        raise ValueError("answer each known checklist item exactly once")
    missing = [c["id"] for c in checklist if c["id"] not in answers]
    if missing:
        raise ValueError(f"no answer for checklist item(s) {missing}")
    out = []
    for item in checklist:
        row = answers[item["id"]]
        if row.get("present") not in ("yes", "no", "unsure"):
            raise ValueError(f'item {item["id"]}: "present" must be "yes", "no" or "unsure"')
        # Detail descriptions can include purely painted features. Keep
        # explicit finish checks locked to mat and legacy detail defaults intact.
        kind = item["kind"]
        if row["present"] == "no":
            if row.get("fix", kind) not in ("mat", "shape"):
                raise ValueError("route a missing detail to mat or shape")
            if row.get("fix") == "mat":
                kind = "mat"
        out.append(
            {
                "id": item["id"],
                "text": item["text"],
                "kind": kind,
                "present": row["present"],
                "note": str(row.get("note") or ""),
                **({"surface": item["surface"], "view": row.get("view")} if "surface" in item else {}),
            }
        )
    score = raw.get("score")
    if type(score) not in (float, int) or not 0 <= score <= 10:
        raise ValueError('"score" must be a number from 0 to 10')
    visual = review_decision.visual(raw)
    if not isinstance(raw.get("issues"), list):
        raise ValueError('"issues" must list required changes and optional refinements')
    corrections, suggestions = [], []
    for issue in raw["issues"]:
        if (not isinstance(issue, dict) or issue.get("from") not in ("mat", "shape", "placement")
                or not isinstance(issue.get("what"), str) or not issue["what"].strip()):
            raise ValueError('each issue needs "from" (mat, shape or placement) and a concrete "what"')
        target = suggestions if review_decision.recorded(issue) else corrections
        target.append({"from": issue["from"], "what": issue["what"],
                       **({"remains": True} if target is suggestions and not review_decision.optional(issue) else {})})
    missing = any(r["present"] == "no" for r in out)
    if not visual and not corrections and not missing:
        raise ValueError("explain a failed visual review with a concrete required issue or missing feature")
    return {
        "visualPass": visual,
        "accept": visual and not missing and not corrections,
        "score": score,
        "checklist": out,
        "issues": [],
        "corrections": corrections,
        **({"suggestions": suggestions} if suggestions else {}),
        "next": None,
    }


@procs.span("render")
def _missing_views(ctx, cid, path, out, views):
    """Old partcheck checkpoints predate the additional orthographic cameras."""
    try:
        scene, low, high = component_inspection.load_scene(path)[:3]
        solid = component_inspection.opaque_geometry(scene)
        renders = {}
        for view in views:
            ctx.check_cancelled()
            passes = component_inspection._passes(scene, solid, low, high, view, top_orientation="x_horiz")
            files = component_inspection._write_passes(out / path.name, view, passes)
            renders.update({f"{view}_{kind}": str(file) for kind, file in files.items()})
        return renders
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        raise Problem(422, tr("部件 {id} 的四视图渲染失败。{why}", id=cid, why=str(exc)),
                      code="WORKFLOW_VIEW_RENDER") from exc


def _review_pictures(ctx, state, best, out):
    from . import part_views

    sheet = state.get("sheet") or {}
    cid = component_id(state)
    mesh = part_views.checked_mesh(cid, best)
    refs = reference_files(state)
    supplemental = sheet_camera.attach({}, sheet)
    views = dict.fromkeys((*_VIEW_ORDER, *supplemental))
    renders = dict(best.get("renders") or {})
    missing = [key for key in views if any(f"{key}_{kind}" not in renders for kind in ("color", "clay"))]
    if missing:
        renders.update(_missing_views(ctx, cid, mesh, out, missing))
        part_views.checked_mesh(cid, best)
    files = {f"{name}.png": Path(path) for name, path in renders.items()}
    for name, path in files.items():
        if not path.is_file():
            raise Problem(422, tr("部件 {id} 的四视图渲染失败。{why}", id=cid, why=name),
                          code="WORKFLOW_VIEW_RENDER")
    pairs = {}
    for key in views:
        row = {"camera": sheet_camera.camera_description(key),
               "color": f"{key}_color.png", "clay": f"{key}_clay.png"}
        if key in component_sheets.VIEWS:
            row["reference"] = f"sheet.png panel {component_sheets.VIEWS.index(key) + 1} in reading order (2x2)"
        elif key in supplemental:
            row["reference"] = supplemental[key]
        pairs[key] = row
    text = "Orthographic model renders and their matching reference panels: " + json.dumps(pairs, ensure_ascii=False)
    if "lit.png" in files:
        text += "\nlit.png shows the model's finish, emission and transparency under lighting."
    text += "\n" + reference_guide(state)
    if state.get("request"):
        text += "\nChanges requested for this version: " + json.dumps(state["request"], ensure_ascii=False)
    return {**refs, **files}, renders, text


def partreview(state: dict[str, Any]) -> dict[str, Any]:
    from . import part_views

    best = {k: v for k, v in state["best"].items() if k not in ("pairedReview", "declinedReview")}
    checklist = _checklist(state)
    ctx: Any = gates.context()
    out = ctx.new_dir()
    listing = out / "checklist.json"
    listing.write_text(
        json.dumps({"items": [{"id": c["id"], "text": c["text"]} for c in checklist]}, indent=2), encoding="utf-8"
    )
    pictures, renders, catalogue = _review_pictures(ctx, state, best, out)
    files = {"checklist.json": listing, **pictures}
    instruction = (
        f"Review the 3D part `{component_id(state)}` ({part_label(state)}) as someone who did not build it. "
        f"{catalogue}\n"
        "The reference can show neighbours, background and components that are built separately; they are not part of it. "
        "Clay shows opaque geometry and depth edges. The colour pass is diffuse only, without reflections or glow. "
        "Go through checklist.json item by item and say for each whether it is "
        'present in the renders: "yes", "no" or "unsure" (hidden or too small to see), with a short note. Then give '
        "a score from 0 to 10 for how close the part is to the reference. Issues are further "
        "differences from the reference that can be seen, empty if there are none. from and fix are mat when changing the surface "
        "alone solves it, and shape when geometry has to change.\n"
        'Answer {"visualPass": <boolean>, "checklist": [{"id": "...", "present": "yes|no|unsure", "note": "...", "fix":"mat|shape"}], "score": <number>, '
        '"issues": [{"from":"mat|shape|placement","what":"specific problem and fix"}]}.'
        + review_decision.GUIDE
    )
    measured = ((best.get("checks") or {}).get("steps") or {}).get("topology_scale_check") or {}
    target = ((state.get("contract") or {}).get("bounds") or {}).get("sizeYUp")
    if target:
        instruction += (
            f"\nRequired XYZ extents (width, height, depth in metres): {target}. "
            f"Actual extents: {measured.get('actualSize')}. "
            "Assembly scales the part into the required box on each axis, so building it again cannot change its overall "
            "proportions. When the reference has others, that is an issue from placement, which goes to the review of the "
            "whole model. What is wrong inside the box is shape."
        )
    instruction += modelling_brief(state)
    candidate = {**best, "renders": renders}
    if (state.get("pairReviews") and not state.get("previous") and not state.get("request")
            and not state.get("assemblyRevision") and not state["sheet"].get("baseline")
            and (best.get("checks") or {}).get("ok") is True):
        def feature_checks(raw):
            if not isinstance(raw.get("issues"), list):
                raise ValueError("issues must be a list, empty when there are no other differences")
            return _check_review(raw, checklist)

        given = {**state, "part": candidate}
        declined = state["best"].get("declinedReview")
        if (declined and best.get("attempts") != attempt_of(state)
                and (state.get("checks") or {}).get("ok") is False
                and (best.get("review") or {}).get("accept") is False):
            # A technically invalid later attempt could not replace this already rejected mesh.
            # Reusing its exact refusal cannot promote it. The independent outer gate still runs.
            part_views.checked_report(component_id(state), given, declined)
            if declined.get("featureSha256") == part_views.observation_key(state, candidate, declined):
                ctx.log(part_label(state), picture=Path(declined["comparison"]))
                return {"review": best["review"], "best": state["best"]}
        report = part_views.inspect(ctx, given, files, features=(instruction, feature_checks))
        review = report.pop("featureReview")
        review["sha256"] = best["sha256"]
        review["comparison"] = report["comparison"]
        review["views"] = report["views"]
        if report["faults"]:
            review["accept"] = False
            review["corrections"].extend({"from": f["fix"], "what": f"{f['view']}: {f['what']}"}
                                         for f in report["faults"])
        report["featureSha256"] = part_views.observation_key(state, {**candidate, "review": review}, report)
        if not review["accept"]:
            candidate["declinedReview"] = report
        elif not review["issues"] and all(r["present"] == "yes" for r in review["checklist"]):
            candidate["pairedReview"] = report
        return {"review": review, "best": candidate}
    instruction += part_views.opposite_guidance({component_id(state): state["sheet"]})
    instruction += inputs.add_to_question(ctx.store, state.get("pictures"), files)
    review = ai.ask(ctx, instruction, lambda raw: _check_review(raw, checklist), files=files, review=True, agent=True).value
    from . import sheets
    sheets._verify_file(state["sheet"], component_id(state))
    part_views.checked_mesh(component_id(state), best)
    review["sha256"] = best["sha256"]
    return {"review": review, "best": candidate}


def review_partreview(state: dict[str, Any]) -> InterruptRequest:
    review = state.get("review") or {}
    lines = [f"{r['text']}：{r['present']}" for r in review.get("checklist") or []]
    lines.extend(f"{key} · {row['status']} · {row['note']}" for key, row in (review.get("views") or {}).items())
    board = {"comparison": review["comparison"]} if review.get("comparison") else {}
    lines.extend(f"{row['from']} · {row['what']}" for row in review.get("corrections") or [])
    if review.get("suggestions"):
        lines.append(tr("可选改进，不影响交付"))
        lines.extend(row["what"] for row in review["suggestions"])
    summary = tr("参考评分 {score}", score=review.get("score")) + "\n" + "\n".join(lines)
    options = [
        {"action": "approve", "label": tr("接受"), "style": "primary"},
        {"action": "revise", "label": tr("按复核意见返工"), "style": "secondary"},
        {"action": "abort", "label": tr("停止"), "style": "danger"},
    ]
    return request(
        state,
        tr("独立复核"),
        summary,
        [*images(board), *images((state.get("best") or {}).get("renders"))],
        options,
        data={"review": review},
    )


def _review_faults(review: dict[str, Any]) -> list[dict[str, str]]:
    found = [
        fault("review", tr("复核发现缺少：{text}", text=r["text"] + (" / " + str(r["note"]) if r.get("note") else "")),
              "shape" if r["kind"] == "shape" else "mat")
        for r in review.get("checklist") or []
        if r["present"] == "no"
    ]
    found += [fault("review", row["what"], row["from"]) for row in review.get("corrections") or []]
    # Legacy free-form notes carry no routing information. They must not
    # override an explicit material-only rejection with a geometry rebuild.
    if not found and not review.get("accept"):
        found += [fault("review", text, "shape") for text in review.get("issues") or []]
    # A legacy refusal without a diagnosis stays unapproved. There is no evidence to rebuild geometry.
    return found


def judge_partreview(state: dict[str, Any]) -> ResumeDecision:
    from . import part_views

    review = state.get("review") or {}
    targets = _targets(_review_faults(review), state)
    # A parent-requested visual repair already has an outer comparison and
    # rework loop. Do not multiply that loop by another full visual retry
    # budget. Technical failures still go through judge_partcheck, and a
    # missing prototype being recovered for the first time gets normal review.
    prior = state.get("previous") or {}
    assembly_repair = state.get("assemblyRevision") and prior.get("glbPath")
    if (review.get("accept") or not targets or assembly_repair or part_views.returning_for_comparison(state)
            or attempt_of(state) - 1 >= _max_rework()):
        return {"action": "approve"}
    faults = _review_faults(review)
    return {"action": "revise", "note": _feedback(faults, targets[:1]), "formValues": {"goto": targets[0]}}


def _import_asset(ctx: Any, state: dict[str, Any], part: dict[str, Any]) -> str:
    def action() -> str:
        record = ctx.store.import_path(
            Path(part["glbPath"]),
            name=f"{ctx.root_run_id}_{component_id(state)}",
            source=f"workflow:{ctx.run_id}:{component_id(state)}",
        )
        return str(record["id"])

    return ctx.kept(f"import:{part.get('sha256') or file_digest(Path(part['glbPath']))}", action)


def apply_partreview(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    ctx: Any = gates.context()
    review = state.get("review") or {}
    best = state["best"]
    seen = {**{k: v for k, v in best.items() if k != "others"}, "review": review}
    if _by_person(decision, "approve") or _by_person(decision, "revise"):
        seen["accepted"] = decision["action"] == "approve"
    best = promote(best, seen, reviewed=True)
    goto = (decision.get("formValues") or {}).get("goto")
    if decision.get("action") == "revise" and goto is None:
        goto = (_targets(_review_faults(review), state) or [None])[0]
    if decision.get("action") == "revise" and goto in ("shape", "mat") and not (goto == "shape" and _locked(state)):
        note = gates.in_words(decision) or _feedback(_review_faults(review), [goto])
        return {"best": best, **prepare_rework(state, goto, note, "review")}
    final = {k: v for k, v in best.items() if k != "others"}
    # The selected version can be an earlier, higher-scoring attempt.
    review = best.get("review") or review
    unsure = [r["text"] for r in review.get("checklist") or [] if r["present"] == "unsure"]
    if unsure:
        ctx.doubt(
            {
                "componentId": component_id(state),
                "nodeId": "partreview",
                "tried": attempt_of(state),
                "what": tr(
                    "{label} 的这些细节复核时看不清，请过目：{items}",
                    label=part_label(state),
                    items="；".join(unsure),
                ),
            }
        )
    if not review.get("accept"):
        _remaining_doubt(ctx, state, best, [r["text"] for r in _review_faults(review)], "partreview")
    return {"best": {**best, "assetId": _import_asset(ctx, state, final)}, "review": {**review, "next": None}}


def route_partreview(state: dict[str, Any]) -> str | None:
    goto = (state.get("review") or {}).get("next")
    if goto == "shape":
        return "shape" if (state.get("backend") or "blender") == "blender" else "ready"
    return "mat" if goto == "mat" else None


def part_output(state: dict[str, Any]) -> dict[str, Any]:
    """What the child run hands to its parent: the best version, and the builder if a person chose it on the way."""
    comp = state.get("component") or {}
    chosen = {"chosenBackend": comp["backend"]} if (comp.get("backendChoice") or {}).get("by") == "user" else {}
    return {**{k: v for k, v in state["best"].items()
               if k not in ("others", "declinedReview", "finishInput")}, **chosen}


def surface_nodes(stage: str) -> list[NodeSpec]:
    return [
        NodeSpec(
            "uv",
            tr("展 UV"),
            stage,
            "program",
            uv,
            saves="unwrapped.glb",
            redo=tr("这一步"),
            review=review_uv,
            route=route_uv,
            routes=("maps", "partcheck"),
            next="mat",
            reads=("shape",), writes=("unwrapped",),
        ),
        NodeSpec(
            "mat",
            tr("写材质"),
            stage,
            "ai",
            mat,
            saves="materials.json",
            redo=tr("只重写材质"),
            review=review_mat,
            apply=apply_mat,
            route=route_mat,
            routes=("mat", "uv"),
            next="maps",
            reads=("unwrapped",), writes=("materials",), guided=True, skills=("assetstudio-modeling/workflow-nodes#mat",),
        ),
        NodeSpec(
            "maps",
            tr("生成贴图"),
            stage,
            "program",
            maps,
            saves="textured.glb",
            redo=tr("这一步"),
            review=review_maps,
            next="partcheck",
            reads=("unwrapped", "materials"), writes=("textured",),
        ),
        NodeSpec(
            "partcheck",
            tr("单件检查"),
            stage,
            "program",
            partcheck,
            saves="checks",
            redo=tr("这一步"),
            review=review_partcheck,
            judge=judge_partcheck,
            apply=apply_partcheck,
            route=route_partcheck,
            validate_decision=validate_partcheck,
            routes=("shape", "ready", "uv", "mat", "choose"),
            next="partreview",
            reads=("textured",), writes=("checks",),
        ),
        NodeSpec(
            "partreview",
            tr("独立复核"),
            stage,
            "ai",
            partreview,
            saves="review",
            redo=tr("只重跑复核"),
            review=review_partreview,
            judge=judge_partreview,
            apply=apply_partreview,
            route=route_partreview,
            routes=("shape", "ready", "mat"),
            reads=("checks",), writes=("review",), guided=True, skills=("assetstudio-modeling/workflow-nodes#partreview",),
        ),
    ]
