"""One LangGraph worker per structure, with independent editable member geometry."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from PIL import Image

from ... import component_assembly, solid_surfaces, stage_quality
from ...solid_surfaces import export_glb
from .. import gates
from . import agent_step, assemble, module_lods, plan, surface
from .module_plan import compact


class ModuleState(TypedDict, total=False):
    moduleId: str
    members: dict
    design: dict
    assetType: str
    siblingBuilt: dict
    palettePatch: dict
    layout: dict
    conceptPath: str
    overlayPath: str | None
    assemblyComparison: str
    camera: dict
    platform: str
    cli: str | None
    round: int
    drafts: dict
    best: dict
    corrections: dict
    previews: dict
    history: list


CONTEXT = """Build your assigned structural module of this 3D game asset. Read the whole concept, neighbour grid,
and assigned local envelopes. Match the drawing closely in three dimensions, including large negative spaces.
Do not reproduce any neighbour geometry. Each assigned member is a LOCAL prototype centred on the origin.
The program handles all copies, placements, pivots, motion, UVs, textures and LOD. No scripting or file calls.
"""

OPERATIONS = """A solid is
["kind","finish",cx,cy,cz,w,h,d,options?]. All 6 numbers are PERCENT of the member's full X,Y,Z size.
The nominal box is -50 to +50 on every axis. +Y up, +Z front. yaw from the layout is applied later.
A 100 wide slab uses the full member width. The complete set is fitted to the envelope once.
Use only shared palette keys. Match the observed depth, contact and separation between surfaces.
Use geometry for visible profile and relief changes. Preserve uninterrupted surfaces where shown.
Avoid invisible filler, coincident edges and overlapping coplanar sheets.
Keep all declared mountOn seams touching. clearanceBoxes maps neighbouring moving nodes to swept
[worldMin,worldMax] metre bounds, including descendants. Leave space in these envelopes except at
mounted bearings. Preserve real nonzero gaps around moving parts, including at the ends of travel.
Build the high-poly source at full fidelity. Retain curved profiles,
bearing seats, fine bevels, support loops and visible seams. The game mesh is derived separately later.

kind box: bevel=0..40 percent of shortest edge; cut=0..45 percent of shorter cross-section axis, for clipped corners.
cylinder: n=even side count 4..64, bevel optional. tube adds hole=1..97 percent inner diameter.
loft: rings array from bottom (-50) to top (+50). Each is [height,width,depth,du,dv] in % of THIS solid.
Width/depth are full positive sizes, 100 is full extent; offsets optional. Use a thin flat tip, never zero.
A loft is rectangular with optional cut, or round if n is given. Use multiple sections to match sloping profiles.
For a changing contour use a loft with outline and optionally endOutline (two convex polygons, matching
corners in the same order). Each ring can also append a sixth value, absolute roll in degrees. Use
interpolate="smooth" for flowing forms with a few measured shoulders, necks and tips. It passes through
each specified ring without bulging beyond it. Keep deliberate planes and creases linear. bands always
corresponds to authored gaps. Prefer one continuous shaped shell to stacked primitives for these forms.
prism: outline=[[u,v],...] simple polygon (-50..50) in cyclic order, extruded along axis. No crossing edges.
Concave profiles may have notches but cannot use hole. Use 3-32 perimeter points, no duplicate endpoint.
rod is different: ["rod","finish",x1,y1,z1,x2,y2,z2,diameter,options?]. Endpoints in member coordinates,
diameter as % of shortest member dimension, computed circular in real metres. Use for diagonal braces.
options are one JSON object, omit defaults. axis="y" (u=X v=Z), "x" (u=Y v=Z), "z" (u=X v=Y).
rotate=[rx,ry,rz] local degrees about the solid centre before arraying. cap and rim are finish ids for
end caps and bevel bands. smooth=true/false. mirror="x" adds a copy across member x=0. array=[count,dx,dy,dz]
includes original, deltas in member %. Count is the FIRST number, an integer 1..48. radial=["y",count]
repeats 2..48 times about member origin. All ring values within -200..200. detail=0 silhouette
or required mount, 1 secondary structure, 2 trim, 3 micro features. Use array and mirror for repeating trim.
Prefer clean feature loops to overlapping faces. Use 32-64 sectors for a prominent round form. Give long
edges a real highlight-catching bevel. The tool expands arrays. A module can contain hundreds of solids.
The layout copies are [x,y,z,w,h,d,yaw,mirrorX,imageBox] in WORLD metres. A yaw triple means
[yaw,pitch,roll] about local Y,X,Z degrees, already applied by assembly. Observe the assigned size and
the visible copy's orientation when interpreting its crop. Keep all members in your scope distinct.
For the referenceCopy, imageAxes lists the three projected displacements [dx,dy] from the negative
to the positive end of the local X,Y,Z axes, in thousandths of the FULL image (right,down).
They already include the copy's rotations and mirror. Use them to distinguish depth from elevation.
When imageAxesError is present these are estimates common to several camera fits. Each error is
the largest offset of that axis vector across the fits in the same units. Do not infer small slopes
from shifts within this tolerance. The whole camera estimate is provisional in this case.
faceEvidence estimates the visible local box faces of the reference copy using the depth-tested layout.
Each face gives [median sRGB hex, light P10, P90, optional accents [hex,cx,cy,cz,w,h,d] in local %].
Check the crop for each accent. These are lit observations, not paint values. Ignore shadows and
neighbours. Respect broad value differences and the widths of actual stripes, panels and apertures.
Match large offsets, overhangs, tapers, asymmetric cross sections and exposed openings before trim.
Seat the actual rotating geometry on pivotLocal, in member %. Cut space for the travel of its neighbours.
For your representative copy, bearingLocal gives [child pivot,axis line] on the host and hostBoundsLocal
gives the [min,max] envelopes of your supports. Both are in YOUR local percentages. A rotated box corner
is not a solid seat. Match the mounting face, leave free travel and keep the load-bearing surface detail=0.
Follow the visible width and height of the main faces, then compare the depths of successive relief layers.
Break up wide planes only where the source has joints, inset frames, stepped rims or real open gaps.
On a pitched copy do not apply the same slope twice. Use the projected axes for any additional local lean.
Where the source has a broken outer edge, vary the envelope at the base as well as the tips.
More options. Pick a few that explain the actual silhouette and relief. Angles are degrees.
* Rectangular corners=[r0,r1,r2,r3] are independent rounded radii in % of the shorter section, starting at
  (-u,-v) around the perimeter. Use instead of cut. bevelEnds=[bottom,top] replaces bevel on straight bodies.
* inset=[[82,82,4,"edge"],[68,68,-18,"lining"]] forms a raised shoulder then a real recessed floor in
  the POSITIVE cap of a convex closed form. Rows [width%,depth%,relative rise%,optional wall finish].
  For off-centre relief add two final offsets in % of top width/depth, e.g. [54,62,-8,"lining",12,3].
  Offsets and sizes refer to the original cap at every step. Only rise accumulates between steps.
  Use strictly decreasing footprints inside the top. Rotate the host to aim its cap. cap sets the floor finish.
* bend=[25,-5] bends the axis towards +u,-v. twist=24 rotates the end. taper=[44,68] scales the end
  to 44%,68%. Use subtle changes with loft rings, asymmetric offsets and oblique ends on organic forms.
* difference=[solid,...] subtracts up to 8 simple unarrayed boxes, prisms or cylinders in SAME member
  coordinates before host rotation. Cross the target wall. Cutter finish lines the opening. Use sparingly.
* fracture=[5,13,27] cuts 5 irregular planes, depth 13%, seed 27.
* Paint real surfaces, never overlay thin colour copies. On lofts, bands=[null,"edge",null] overrides
  the wall finish between consecutive rings (one entry per gap). On sectioned solids except rods and
  sweeps, facets=[null,"lining",null,"edge"] selects walls facing local +u,+v,-u,-v, before deformation.
  Eight entries also cover diagonal sectors. A null band uses facets, then the base finish. Keep distinct
  treatments on exposed and inset faces when the reference shows a transition, without painting shadows.
* ["sweep","finish",[[x,y,z],...],width,depth,options?] follows a path with true mitred corners. Width,
  depth in % of shortest MEMBER dimension. Choose n for round, cut for box, outline for convex section.
  On smoothly turning rails, tubing or stems add bendRadius in those units. Use a few tangent corners,
  radius larger than the half-diagonal of the section and straight spans longer than two radii.
  Optional up=[0,1,0] orients section depth on the first span. Leave sharp mitres on angular frames.
  To close a loop, repeat its first path point exactly as the final point. The seam is welded without caps.
* curve=[count,[x,y,z],[x,y,z],...] spaces copies along a path with local X tangent. Place near local 0.
  scatter={"on":0,"count":10,"seed":4,"normal":[0,1,0],"tilt":20,"scale":25,"spacing":"auto"} samples
  an earlier solid's real surface facing normal. Local +Y points out. Use a small local offset to seat
  the base. Use "auto" to spread centres on the available faces. Keep each copy small enough to fit.
  Numeric spacing is a hard minimum in % of the entire support's longest span, even for a small cap.
  tilt, spin, scale variation (%) and spacing are optional.
Read the whole image for large breaks, slopes and relief before detailing. Keep broad support surfaces
continuous except designed openings. Put major structure first, then add details supported by the reference.
Compare widths at the base, middle and tip of a taper. Match offsets of its centreline and the visible
overlap between layers. Vary heights and spacing where the source has an irregular silhouette.
Match the observed regularity of repeated forms. Keep local surface changes within their measured extent.
Use rim or facets only where the corresponding surface differs. Brightness alone does not imply emission.
Never fill a motion clearance box with stationary detail. Surface geometry and voids must work from
all directions. Finish keys are names from the palette, including examples above, substitute actual names.
"""

CREATE = 'Output {"members":{"member_id":[solid,solid,...]}} for each required new member.\n'
BUILD = CONTEXT + CREATE + OPERATIONS

REVISE = """Local repair. Prior operations are already retained by the editor. Do not reprint them.
Use assembly_comparison.png when supplied (concept left, last assembly right), previous_unit images
and feedback together. Verify which profile, gap or finish needs changing before selecting an edit.
Visible-copy statistics pool the first surfaces in the concept view. Use them to locate a reported
discrepancy. Values include lighting and occlusion. Never use lit RGB as albedo, bake shadows into a
finish or grow a neighbour to cover a gap. Work only on visible faults confirmed in the images.
Do not duplicate neighbouring features in an isolated view. A finishOnly member accepts edits to
finish, rim, cap, bands and facets, AND may include a top-level "palettePatch" mapping finish keys to
refined palette parameters (array or object with color, roughness, metallic, surface, clearcoat,
transmission, ior, volume, edge, contact, emission, opacity, variation, alphaMode, alphaCutoff, doubleSided).
Keep a finishOnly member's shape, placement, detail, and count unchanged.
Return {"patches":{"member_id":{"edit":{"1":{"cy":12,"bend":[9,0],"bevel":3}},"replace":{"0":solid},"remove":[2],"append":[solid]}},"palettePatch":{"finish_id":{"color":"aabbcc","roughness":0.35}}}.
Prefer edit with changed fields only. Allowed fields are finish,cx,cy,cz,w,h,d (rod uses x1,y1,z1,x2,y2,z2,diameter,
sweep uses path,width,depth) and individual option names. null removes an option. Use replace to change kind.
Keys in previous are the exact operation indices. For identical field edits on several operations, use a
comma-separated index key such as "1,3,5". Never edit, replace or remove the same index twice. Omit
unused fields. Keep good silhouettes, colours, all unaffected operations and neighbouring members intact.
Change just the fields causing the discrepancy. Reserve complete reconstruction for a different design.
"""


def _profile_options(row):
    """An explicit end/corner profile fully specifies the legacy uniform one."""
    if not isinstance(row, list) or not row or not isinstance(row[-1], dict):
        return row
    options = row[-1].copy()
    for specific, uniform in (("bevelEnds", "bevel"), ("corners", "cut")):
        if specific in options:
            options.pop(uniform, None)
    return [*row[:-1], options]


def _edit_fields(old, updates):
    """Patch a single operation without giving a worker a path into the rest of the recipe."""
    from ...solid_model import OPTIONS

    if not isinstance(updates, dict) or not updates or not isinstance(old, list) or len(old) < 3:
        raise ValueError("each edit needs named fields of one solid")
    keys = {"rod": ("x1", "y1", "z1", "x2", "y2", "z2", "diameter"), "sweep": ("path", "width", "depth")}.get(
        old[0], ("cx", "cy", "cz", "w", "h", "d")
    )
    row = list(old)
    settings = dict(row.pop()) if isinstance(row[-1], dict) else {}
    if len(row) != len(keys) + 2:
        raise ValueError("invalid prior operation")
    for pair in (("bevel", "bevelEnds"), ("cut", "corners"), ("scatter", "curve")):
        if any(updates.get(k) is not None for k in pair):
            for k in pair:
                settings.pop(k, None)
    for name, value in updates.items():
        if name in keys:
            row[keys.index(name) + 2] = value
        elif name == "finish":
            row[1] = value
        elif name in OPTIONS:
            if value is None:
                settings.pop(name, None)
            else:
                settings[name] = value
        else:
            raise ValueError(f"unknown operation field {name}")
    return _profile_options(row + ([settings] if settings else []))


def _changes(old, patch):
    if (
        not isinstance(patch, dict)
        or not patch
        or set(patch) - {"edit", "replace", "remove", "append"}
        or not isinstance(patch.get("edit", {}), dict)
        or not isinstance(patch.get("replace", {}), dict)
        or not isinstance(patch.get("remove", []), list)
        or not isinstance(patch.get("append", []), list)
    ):
        raise ValueError("use edit/replace/remove/append to edit the existing member")
    replace = patch.get("replace", {})
    edit = {}
    for group, updates in patch.get("edit", {}).items():
        if not isinstance(group, str) or len(group) > 8 * len(old):
            raise ValueError("invalid edit indices")
        for key in group.split(","):
            key = key.strip()
            if key in edit:
                raise ValueError("duplicate edit index")
            edit[key] = updates
    remove = patch.get("remove", [])
    if any(type(i) is not int or not 0 <= i < len(old) for i in remove) or len(set(remove)) != len(remove):
        raise ValueError("invalid removal index")
    if set(edit) & set(replace) or (set(edit) | set(replace)) - {
        str(i) for i in range(len(old)) if i not in remove
    }:
        raise ValueError("unknown, repeated or removed replacement index")
    updated = []
    for i, s in enumerate(old):
        if i in remove:
            continue
        key = str(i)
        row = _edit_fields(s, edit[key]) if key in edit else replace.get(key, s)
        if remove and isinstance(row, list) and row and isinstance(row[-1], dict):
            # On retained rows scatter still refers to the old index space.
            scatter = row[-1].get("scatter")
            if isinstance(scatter, dict) and type(scatter.get("on")) is int:
                source = scatter["on"]
                if source in remove:
                    raise ValueError("cannot remove the surface used by a retained scatter field")
                shifted = source - sum(j < source for j in remove)
                row = [*row[:-1], {**row[-1], "scatter": {**scatter, "on": shifted}}]
        updated.append(row)
    updated.extend(patch.get("append", []))
    if updated == old:
        raise ValueError("the repair has no changes")
    return updated


def _dimensions(row):
    c = row["component"]
    bounds = (row.get("contract") or {}).get("bounds") or {}
    return bounds.get("sizeYUp") or plan.representative(c)["sizeYUp"]


def _prior(row):
    path = (row.get("previous") or {}).get("constructionPath")
    return json.loads(Path(path).read_text(encoding="utf-8"))["solids"] if path and Path(path).is_file() else None


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sources(state, active):
    previous = {}
    for cid in active:
        path = (state.get("drafts") or {}).get(cid, {}).get("constructionPath")
        before = _load(path)["solids"] if path else _prior(state["members"][cid])
        if before:
            previous[cid] = before
    return previous


def _project_axes(centre, frame, camera):
    """Use only local directions and scales supported by every plausible camera."""
    from . import reference_fit

    uncertain = camera.get("ambiguous")
    views = (camera.get("candidates") or []) if uncertain else [camera]
    if uncertain and len(views) < 2:
        return {}
    axes = frame.T * 0.5
    pts = np.stack((centre - axes, centre + axes))
    vectors = []
    for view in views:
        if not (view.get("image") and view.get("distance") and view.get("target")):
            return {}
        w, h = view["image"]["aspect"]
        start, end = reference_fit.project(
            pts, np.asarray(view["target"]), reference_fit.camera_values(view), h / w
        )
        projected = (end - start) * [1000, 1000 * w / h]
        if not np.all(np.abs(projected) < 2000):
            return {}
        vectors.append(projected)
    if not uncertain:
        return {"imageAxes": vectors[0].round(1).tolist()}
    vectors = np.asarray(vectors)
    # A poorly constrained focal length can still give the same crop axes.
    # Reject near end-on axes, opposed views and large foreshortening changes.
    lengths = np.linalg.norm(vectors, axis=-1)
    span = np.linalg.norm(vectors[:, None] - vectors, axis=-1).max(axis=(0, 1))
    if np.any(lengths < 3) or np.any(span > 0.26 * lengths.max(axis=0)):
        return {}
    mean = vectors.mean(axis=0).round(1)
    spread = np.linalg.norm(vectors - mean, axis=-1).max(axis=0)
    return {"imageAxes": mean.tolist(), "imageAxesError": (np.ceil(spread * 10) / 10).tolist()}


def _local_frame(comp, camera):
    """Relate the crop to the prototype, including a mirrored representative."""
    place = plan.representative(comp)
    centre = np.asarray(place["centerYUp"], float)
    scale = np.array(place["sizeYUp"], float)
    if place.get("mirrorX"):
        scale[0] *= -1
    frame = component_assembly.placement_rotation(place) * scale
    result = {}
    pivot = assemble._placement_pivot(comp, place)
    if pivot is not None:
        local = np.linalg.solve(frame, np.asarray(pivot) - centre) * 100
        result["pivotLocal"] = local.round(2).tolist()
    result.update(_project_axes(centre, frame, camera))
    return result


def _finish_only(row, previous):
    return bool(
        previous
        and row.get("start") == "mat"
        and row.get("assemblyRevision")
        and ((row.get("previous") or {}).get("checks") or {}).get("ok")
    )


def _instructions(state, active, previous):
    required = {}
    for cid in active:
        row = state["members"][cid]
        comp = row["component"]
        required[cid] = {
            "size": _dimensions(row),
            "details": comp["details"],
            "referenceCopy": plan.representative(comp)["id"],
            **({"finishOnly": True} if _finish_only(row, previous.get(cid)) else {}),
            **_local_frame(comp, state["camera"]),
            "fix": (state.get("corrections") or {}).get(cid) or row.get("feedback"),
        }
    view = {
        k: state["camera"][k]
        for k in ("azimuthDeg", "elevationDeg", "fovDeg", "roll", "ambiguous")
        if k in state["camera"]
    }
    instruction = BUILD
    indexed = {cid: dict(enumerate(rows)) for cid, rows in previous.items()}
    if previous:
        instruction = CONTEXT + OPERATIONS + REVISE
        if set(active) - previous.keys():
            instruction += "Include a members map only for required IDs absent from previous. " + CREATE
        else:
            instruction += "All members already exist. Return only patches for the required IDs.\n"
    return instruction + compact(
        {
            "module": state["moduleId"],
            "required": required,
            "camera": view,
            "style": state["design"]["style"],
            "palette": state["design"]["palette"],
            "layout": state["layout"],
            "previous": indexed,
        }
    )


def _invalid_rows(recipe, first, reason):
    """Collect independent failures in one repair instruction. Run this extra
    pass only on rejection, and never expand a whole array just to diagnose it.
    Combined safety limits and scatter dependencies need the full compiler.
    """
    from ... import solid_model

    rows = recipe["solids"]
    errors = [{"index": first, "reason": reason, "operation": rows[first]}]
    for i in range(first + 1, min(len(rows), first + 65)):
        row = rows[i]
        if len(errors) >= 12:
            break
        if (
            isinstance(row, list)
            and row
            and isinstance(row[-1], dict)
            and {"scatter", "fracture", "difference"}.intersection(row[-1])
        ):
            continue
        try:
            shell = next(
                solid_model._expand(
                    row,
                    np.asarray(recipe["size"]),
                    i,
                    0,
                    True,
                    construction_version=recipe.get("constructionVersion", 2),
                )
            )
            unknown = set(shell.finishes) - set(recipe["palette"])
            if unknown:
                raise ValueError(f"undefined finishes {sorted(unknown)}")
        except (ValueError, TypeError, IndexError, OverflowError, StopIteration) as exc:
            errors.append({"index": i, "reason": str(exc)[:220], "operation": row})
    return errors


def _module_shape_schema(active: list[str], previous: dict[str, Any]) -> dict[str, Any]:
    missing_prev = [cid for cid in active if cid not in previous]
    props: dict[str, Any] = {
        "members": {
            "type": "object",
            "additionalProperties": {"type": "array"},
        },
        "patches": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "edit": {"type": "object"},
                    "replace": {"type": "object"},
                    "remove": {"type": "array", "items": {"type": "integer"}},
                    "append": {"type": "array"},
                },
                "additionalProperties": False,
            },
        },
        "palettePatch": {
            "type": "object",
            "additionalProperties": True,
        },
    }
    schema: dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
    if not previous:
        schema["required"] = ["members"]
    elif not missing_prev:
        schema["anyOf"] = [{"required": ["patches"]}, {"required": ["palettePatch"]}]
    return schema


def _module_review_schema(active: list[str]) -> dict[str, Any]:
    member_schema = {
        "type": "object",
        "required": ["score", "features", "issues"],
        "properties": {
            "score": {"type": "number", "minimum": 0, "maximum": 10},
            "features": {"type": "string"},
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["from", "what"],
                    "properties": {
                        "from": {"type": "string", "enum": ["shape", "mat", "placement"]},
                        "what": {"type": "string"},
                    },
                },
            },
        },
    }
    return {
        "type": "object",
        "required": ["members"],
        "properties": {
            "members": {
                "type": "object",
                "required": list(active),
                "properties": {cid: member_schema for cid in active},
                "additionalProperties": False,
            }
        },
        "additionalProperties": False,
    }


def _validate_answer(raw, state, active, previous):
    unknown_top = set(raw) - {"members", "patches", "palettePatch"}
    if unknown_top:
        raise ValueError(f"unexpected fields in module answer: {sorted(unknown_top)}")
    made, patches = raw.get("members", {}), raw.get("patches", {})
    if not isinstance(made, dict) or not isinstance(patches, dict):
        raise ValueError("members and patches must be maps")  # noqa: TRY004 - ask_json retries ValueError

    base_palette = solid_surfaces.validate_palette(state["design"]["palette"])
    raw_palette_patch = raw.get("palettePatch")
    palette_changed_keys: set[str] = set()
    if raw_palette_patch is not None:
        effective_palette, patched_entries = solid_surfaces.apply_palette_patch(base_palette, raw_palette_patch)
        palette_changed_keys = {
            k for k, v in patched_entries.items() if base_palette.get(k) != v
        }
        if not palette_changed_keys:
            raise ValueError("palettePatch has no effective changes")
    else:
        effective_palette = base_palette

    finish_only_ids = {cid for cid in active if _finish_only(state["members"][cid], previous.get(cid))}
    # A finishOnly member may refine finishes strictly via palettePatch without re-editing solid keys.
    omitted_finish_only = {cid for cid in finish_only_ids if cid not in made and cid not in patches and palette_changed_keys}
    covered = set(made) | set(patches) | omitted_finish_only
    if set(made) & set(patches) or covered != set(active) or set(patches) - set(previous):
        raise ValueError(f"supply exactly these members once: {list(active)}")
    for cid in active:
        if cid in finish_only_ids and cid in patches:
            patch = patches.get(cid)
            if (
                not isinstance(patch, dict)
                or set(patch) != {"edit"}
                or not isinstance(patch["edit"], dict)
                or any(
                    not isinstance(row, dict) or set(row) - {"finish", "cap", "rim", "bands", "facets"}
                    for row in patch["edit"].values()
                )
            ):
                raise ValueError(f"{cid}: finishOnly allows only patches.edit of finish, cap, rim, bands or facets")
    plans = {
        cid: (
            made[cid]
            if cid in made
            else _changes(previous[cid], patches[cid])
            if cid in patches
            else list(previous[cid])
        )
        for cid in active
    }
    output = {}
    failures = {}
    for cid in active:
        row = state["members"][cid]
        solids = plans[cid]
        if isinstance(solids, list):
            solids = plans[cid] = [_profile_options(s) for s in solids]
        try:
            recipe = {
                "solids": solids,
                "size": _dimensions(row),
                "palette": effective_palette,
                "purpose": "highpoly",
                "density": 1024,
                "tileSize": 512,
                "constructionVersion": module_lods.CONSTRUCTION_VERSION,
            }
            if cid in finish_only_ids:
                # Preserve the construction frame and tessellation of older
                # masters as well. A finish key can affect rod welding.
                from .geometry_cache import mesh_digest

                old_path = row["previous"].get("constructionPath")
                prior = _load(old_path) if old_path else {}
                for field in ("size", "density", "tileSize", "constructionVersion", "resolutions"):
                    if field in prior:
                        recipe[field] = prior[field]
                before = module_lods.detail_shells({**recipe, "palette": base_palette, "solids": previous[cid]})
                shells = module_lods.detail_shells(recipe)
                if mesh_digest(before, include_finishes=False) != mesh_digest(shells, include_finishes=False):
                    raise ValueError("finishOnly must preserve the assembled geometry and UVs")
                used_finishes = {f for s in shells for f in s.finishes}
                finishes_changed = not all(a.finishes == b.finishes for a, b in zip(before, shells, strict=True))
                palette_affects_member = bool(used_finishes & palette_changed_keys)
                if not finishes_changed and not palette_affects_member:
                    raise ValueError("finishOnly must change an actual surface")
            else:
                shells = module_lods.detail_shells(recipe)
            # This validation can recur during a single-field repair. Serialize
            # only the final successful recipe in the shape node.
            for shell in shells:
                unknown = set(shell.finishes) - set(recipe["palette"])
                if unknown:
                    raise ValueError(f"solids[{shell.source}]: undefined finishes {sorted(unknown)}")
        except ValueError as exc:
            if cid in finish_only_ids:
                raise ValueError(f"{cid}: invalid surface edit: {exc}") from exc
            match = re.match(r"solids\[(\d+)\]:", str(exc))
            if match and isinstance(solids, list) and int(match[1]) < len(solids):
                if "safety limit" in str(exc):
                    # A global overflow cannot be corrected by replacing just
                    # the last innocent operation that crossed the boundary.
                    raise ValueError(f"{cid}: {exc}") from exc
                failures[cid] = _invalid_rows(recipe, int(match[1]), str(exc))
                continue
            raise ValueError(f"{cid}: {exc}") from exc
        output[cid] = recipe
    if failures:

        def restore(data):
            replacements = data.get("repair")
            if not isinstance(replacements, dict) or set(replacements) != set(failures):
                raise ValueError("correct every listed member")
            fixed = {cid: list(rows) for cid, rows in plans.items()}
            for cid, issues in failures.items():
                changes = replacements[cid]
                if len(issues) == 1 and isinstance(changes, list):
                    changes = {str(issues[0]["index"]): changes}
                if not isinstance(changes, dict) or set(changes) != {str(info["index"]) for info in issues}:
                    raise ValueError(f"{cid}: repair exactly the listed indices")
                for info in issues:
                    fixed[cid][info["index"]] = changes[str(info["index"])]
            locked = {k: patches[k] for k in patches if k in finish_only_ids}
            payload = {"members": {k: v for k, v in fixed.items() if k not in locked and k not in omitted_finish_only}, "patches": locked}
            if raw_palette_patch is not None:
                payload["palettePatch"] = raw_palette_patch
            return _validate_answer(
                payload,
                state,
                active,
                previous,
            )

        task = (
            BUILD + "\nCorrect only these invalid solid operations. Retain their intended shape and finish. "
            'Return {"repair":{"member_id":{"index":single_corrected_solid}}}. '
            "Use the exact decimal indices shown. No whole members or unrelated changes. "
            + compact({"problems": failures, "finishes": list(effective_palette)})
        )
        raise agent_step.RepairAnswer(str(failures)[:500], task, restore)
    return output


def _sources_for_cli(state, active):
    files = {"concept.png": Path(state["conceptPath"])}
    # A new worker has no history of the preceding assembly. Show the
    # actual failed revision and one sheet per unit, not every instance.
    comparison = state.get("assemblyComparison")
    if comparison and Path(comparison).is_file():
        files["assembly_comparison.png"] = Path(comparison)
    elif state.get("overlayPath") and Path(state["overlayPath"]).is_file():
        files["layout.png"] = Path(state["overlayPath"])
    if not state.get("previews"):
        for cid in active:
            prior = state["members"][cid].get("previous") or {}
            sheet = (prior.get("renders") or {}).get("sheet")
            if sheet and len(files) < 5 and Path(sheet).is_file() and Path(sheet) not in files.values():
                files[f"previous_unit_{cid}.png"] = Path(sheet)
    for cid in active:
        path = state["members"][cid]["component"].get("cropPath")
        if path and Path(path).is_file() and len(files) < 8:
            files[f"crop_{cid}.png"] = Path(path)
    return files


def _prior_attempts(state, cid):
    row = state["members"][cid]
    if not row.get("assemblyRevision"):
        return 0
    return int((row.get("previous") or {}).get("attempts") or 0)


def _active(state):
    return list(state.get("corrections") or state["members"])


def _compile_stage(state, stage, recipes=None):
    ctx = gates.context()
    folder = ctx.new_dir()
    drafts = dict(state.get("drafts") or {})
    for i, cid in enumerate(_active(state)):
        ctx.check_cancelled()
        draft = dict(drafts.get(cid) or {})
        if recipes:
            path = folder / f"design_{i}.json"
            path.write_text(compact(recipes[cid]), encoding="utf-8")
            draft = {"constructionPath": str(path), "constructionSha256": plan._file_sha(path)}
        recipe = _load(draft["constructionPath"])
        shells = module_lods.detail_shells(recipe)
        data = export_glb(
            shells,
            recipe["palette"],
            stage=stage,
            texels_per_metre=recipe["density"],
            tile_size=recipe.get("tileSize", 256),
        )
        path = folder / f"member_{i}.glb"
        path.write_bytes(data)
        draft[stage + "Path"] = str(path)
        if stage == "maps":
            draft.update(
                glbPath=str(path),
                sha256=hashlib.sha256(data).hexdigest(),
                backend="procedural",
                materials={"palette": recipe["palette"]},
                attempts=_prior_attempts(state, cid) + state["round"],
                triangles=sum(2 * len(s.faces) for s in shells),
            )
        drafts[cid] = draft
    return {"drafts": drafts}


def module_shape(state):
    active = _active(state)
    previous = _sources(state, active)
    files = _sources_for_cli(state, active)
    if state.get("previews"):
        files["previous_preview.png"] = Path(state["previews"]["sheet"])
    recipes = agent_step.ask_json(
        "build_module",
        _instructions(state, active, previous),
        files=files,
        check=lambda data: _validate_answer(data, state, active, previous),
        cli=state.get("cli"),
        output_schema=_module_shape_schema(active, previous),
    )
    update: dict[str, Any] = {**_compile_stage(state, "shape", recipes), "round": int(state.get("round") or 0) + 1}
    base_palette = solid_surfaces.validate_palette(state["design"]["palette"])
    merged_palette = dict(base_palette)
    patch_delta: dict[str, Any] = dict(state.get("palettePatch") or {})
    for recipe in recipes.values():
        for key, val in (recipe.get("palette") or {}).items():
            if base_palette.get(key) != val:
                merged_palette[key] = val
                patch_delta[key] = val
    if patch_delta:
        update["design"] = {**state["design"], "palette": merged_palette}
        update["palettePatch"] = patch_delta
    return update


def module_maps(state):
    return _compile_stage(state, "maps")


def _check_member(draft, row, platform, *, asset_type: str = "rigid_assembly"):
    glb = Path(draft["glbPath"])
    recipe = _load(draft["constructionPath"])
    size = _dimensions(row)
    from ...motion_edit import _load_glb
    from .deliver_steps import _measure_glb_mesh_stats

    physical = _measure_glb_mesh_stats(glb)
    topology = stage_quality.check_topology(glb, high_poly=True, require_closed=asset_type != "cutout_foliage")
    uv = stage_quality.check_uvs(glb, platform="pc")
    problems = []
    metrics = {}
    for tag, result in (("topology", topology), ("uv", uv)):
        for test in result["checks"]:
            if not test["passed"]:
                problems.append(f"{tag}: {test['name']} {test['detail']}")
        metrics[tag] = result["metrics"]
    if any(abs(a - b) > max(abs(b) * 1e-4, 1e-5) for a, b in zip(physical["size"], size)):
        problems.append("contract size mismatch")
    if physical["quadRatio"] != 1:
        problems.append("missing quad boundaries")
    doc = _load_glb(glb)
    if (
        not uv["metrics"]["verifiedTiledSets"]
        or uv["metrics"]["verifiedTiledSets"] != uv["metrics"]["textureSetCount"]
    ):
        problems.append("unverified or folded surface maps")
    for mat in doc.gltf["materials"]:
        name = mat["name"]
        params = recipe["palette"][name]
        flags = solid_surfaces.palette_render_flags(params)
        expected_alpha = flags.get("alphaMode") or ("BLEND" if params[5] < 1 else None)
        if expected_alpha == "MASK":
            if mat.get("alphaMode") != "MASK":
                problems.append(f"missing alpha cutout on {name}")
        elif expected_alpha == "BLEND" and mat.get("alphaMode") != "BLEND":
            problems.append(f"missing transparency on {name}")
        if flags.get("doubleSided") and not mat.get("doubleSided"):
            problems.append(f"missing doubleSided on {name}")
        if params[4] and not any(mat.get("emissiveFactor", [])):
            problems.append(f"missing emission on {name}")
    return {
        "ok": not problems,
        "issues": problems,
        "score": max(0, 10 - 3 * len(problems)),
        "metrics": metrics,
        "faults": [surface.fault("module", p, "shape") for p in problems],
    }


def _prototype_items(components, items):
    """Select one complete physical unit for the module view, never the scene layout.

    Anchor on the largest member that has no parent inside the module. Match
    other placements in world space, ignoring list order. A mounting plate
    with two attached arms keeps both arms if that pattern repeats as a unit.
    The assembly items already hold world pivots relative to the *original*
    first placement, so do not rebase them by truncating placements earlier.
    """
    from scipy.optimize import linear_sum_assignment

    roots = [c for c in components.values() if (c.get("joint") or {}).get("parent") not in components]
    anchor = max(
        roots or list(components.values()), key=lambda c: float(np.prod(plan.representative(c)["sizeYUp"]))
    )
    parents = anchor["placements"]
    selected = plan.representative(anchor)
    slot = parents.index(selected)
    if len(parents) == 1:
        return items
    positions = np.array([p["centerYUp"] for p in parents])
    keep = {selected["id"]}
    for member in components.values():
        if member["id"] == anchor["id"]:
            continue
        placements = member["placements"]
        if len(placements) < len(parents) or len(placements) % len(parents):
            # The copies do not describe the same repeated subassembly.
            keep.update(p["id"] for p in placements)
            continue
        copies = len(placements) // len(parents)
        centres = np.array([p["centerYUp"] for p in placements])
        distance = np.linalg.norm(centres[None, :, :] - positions[:, None, :], axis=-1)
        # Equal capacity on both sides prevents two neighbouring parents from
        # taking the same child. Preserve all sockets per physical unit.
        rows, columns = linear_sum_assignment(np.repeat(distance, copies, axis=0))
        keep.update(placements[i]["id"] for i in columns[rows // copies == slot])
    return [item for item in items if item["id"] in keep]


def _previews(state, drafts, out):
    components = {cid: r["component"] for cid, r in state["members"].items()}
    items, _, missing = assemble.assembly_items({"components": components, "built": drafts})
    if missing:
        raise ValueError(f"missing member: {missing}")
    combined = out / "module.glb"
    visible = _prototype_items(components, items)
    component_assembly.assemble_components(visible, combined, authoring=True)
    cam = state["camera"]
    az, el = float(cam.get("azimuthDeg", 35)), float(cam.get("elevationDeg", 26))
    from ...inspection_rays import Inspector

    inspector = Inspector(combined, authoring=True)
    hero = out / "prototype.png"
    frame = inspector.frame(az, el, size=640)
    Image.fromarray(frame.rgba).save(hero)
    sheet = Image.new("RGB", (2 * 448, 2 * 448), (241, 241, 243))
    for i, (a, e) in enumerate(((az, el), (az + 185, 15), (0, 6), (90, 48))):
        frame = inspector.frame(a, e, size=448)
        sheet.paste(assemble._on_white(frame.rgba), (i % 2 * 448, i // 2 * 448))
    path = out / "review.png"
    sheet.save(path)
    return {
        "sheet": str(path),
        "hero": str(hero),
        "glbPath": str(combined),
        "visible": [i["id"] for i in visible],
        "placements": len(items),
    }


def _parting_lines(recipe):
    """Open the minimum weld-safe gap between mirrored trim bodies.

    Only use on authored, axis-aligned boxes after detecting coincident
    faces. Protect load-bearing members, CSG features and published masters.
    Offsets and widths use percent of the requested local bounds.
    """
    if (
        not 3 <= recipe.get("constructionVersion", 1) <= module_lods.CONSTRUCTION_VERSION
        or "geometrySha256" in recipe
    ):
        return None
    size = recipe["size"]
    eps = max(max(size) * 1.0e-5, 1.0e-6)
    solids = recipe["solids"][:]
    edits = []
    for index, op in enumerate(solids):
        if len(op) != 9 or op[0] != "box" or not isinstance(op[-1], dict):
            continue
        params = op[-1]
        if (
            params.get("detail", 0) < 1
            or params.get("mirror") not in ("x", "y", "z")
            or set(params) - {"axis", "cut", "bevel", "smooth", "mirror", "detail", "cap", "rim"}
        ):
            continue
        axis = "xyz".index(params["mirror"])
        offset, width = op[2 + axis], op[5 + axis]
        gap = abs(offset) * 2 - width
        margin = (4 * eps) * 100 / size[axis]
        if gap > margin / 2 or margin - gap > width * 0.01 or offset == 0:
            continue
        change = (margin - gap) * 0.5
        copy = op[:]
        copy[2 + axis] = offset + (change * 0.5 if offset > 0 else -change * 0.5)
        copy[5 + axis] = width - change
        solids[index] = copy
        edits.append(index)
    if edits:
        return {**recipe, "solids": solids}, edits
    return None


def _repair_parting_lines(state, cid, draft, report):
    topology = report["metrics"]["topology"]
    if report["ok"] or not (topology.get("duplicateFaces") or topology.get("interiorFaces")):
        return None
    change = _parting_lines(_load(draft["constructionPath"]))
    if not change:
        return None
    recipe, edits = change
    one = {**state, "corrections": {cid: report["issues"]}}
    try:
        made = _compile_stage(one, "shape", {cid: recipe})
        candidate = _compile_stage({**one, **made}, "maps")["drafts"][cid]
        verified = _check_member(candidate, state["members"][cid], state["platform"])
    except (ArithmeticError, ValueError):
        return None
    if not verified["ok"] or candidate["triangles"] != draft["triangles"]:
        return None
    return {
        **candidate,
        "checks": verified,
        "partingLineRepair": {
            "indices": edits,
            "source": draft["constructionPath"],
            "sourceHash": draft["constructionSha256"],
            "issues": report["issues"],
        },
    }


def _components_from_layout(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build component placement maps for both module members and spatial-context siblings."""
    comps: dict[str, dict[str, Any]] = {}
    for cid, row in (state.get("members") or {}).items():
        if isinstance(row, dict) and isinstance(row.get("component"), dict):
            comps[cid] = row["component"]
    for cid, info in (state.get("layout") or {}).items():
        if cid in comps or not isinstance(info, dict):
            continue
        if isinstance(info.get("component"), dict):
            comps[cid] = info["component"]
            continue
        copies = info.get("copies") or []
        placements = []
        for idx, entry in enumerate(copies):
            if not isinstance(entry, list) or len(entry) < 7:
                continue
            rot = entry[6]
            rot_fields = (
                {"rotationYDeg": float(rot[0]), "rotationXDeg": float(rot[1]), "rotationZDeg": float(rot[2])}
                if isinstance(rot, list) and len(rot) == 3
                else {"rotationYDeg": float(rot)}
            )
            placements.append({
                "id": f"{cid}_{idx + 1}",
                "centerYUp": [float(v) for v in entry[:3]],
                "sizeYUp": [float(v) for v in entry[3:6]],
                **rot_fields,
                "mirrorX": bool(entry[7]) if len(entry) > 7 else False,
            })
        if placements:
            comps[cid] = {
                "id": cid,
                "placements": placements,
                "embedIn": list(info.get("embedIn") or []),
                "mountOn": list(info.get("mountOn") or []),
                **({"joint": info["joint"]} if info.get("joint") else {}),
            }
    return comps


def dry_run_module_contacts(
    state: dict[str, Any],
    drafts: dict[str, Any],
    *,
    sibling_built: dict[str, Any] | None = None,
    max_penetration_pct: float = 8.0,
    contact_tol_m: float | None = None,
) -> dict[str, Any]:
    """Incremental dry-run OBB + mesh clearance check of module drafts against peers and siblings.

    Runs in an ephemeral temp directory without importing into Store or running Cycles renders.
    """
    from ... import mesh_clearance
    from ...assembly_constraints import signed_gap

    active = [cid for cid in _active(state) if (drafts.get(cid) or {}).get("glbPath") and Path(drafts[cid]["glbPath"]).is_file()]
    active_set = set(active)
    if not active:
        return {"ok": True, "checkedMembers": [], "checkedSiblings": [], "conflicts": [], "summary": []}

    comps = _components_from_layout(state)
    sibs = sibling_built if sibling_built is not None else (state.get("siblingBuilt") or {})
    built_map: dict[str, dict[str, Any]] = {}
    checked_siblings: list[str] = []
    for cid, part in drafts.items():
        if isinstance(part, dict) and part.get("glbPath") and Path(part["glbPath"]).is_file() and cid in comps:
            built_map[cid] = part
    for cid, part in sibs.items():
        if cid not in built_map and isinstance(part, dict) and part.get("glbPath") and Path(part["glbPath"]).is_file() and cid in comps:
            built_map[cid] = part
            checked_siblings.append(cid)

    if len(built_map) < 2:
        return {
            "ok": True,
            "checkedMembers": sorted(active_set),
            "checkedSiblings": sorted(checked_siblings),
            "conflicts": [],
            "summary": [],
        }

    all_sizes = [max(pl["sizeYUp"]) for cid in built_map for pl in comps[cid].get("placements") or [] if pl.get("sizeYUp")]
    span = max(all_sizes, default=1.0)
    tol = float(contact_tol_m) if contact_tol_m is not None else max(0.005, span * 0.004)

    embedded_pairs: set[frozenset[str]] = set()
    mount_pairs: set[tuple[str, str]] = set()
    for cid, comp in comps.items():
        for target in comp.get("embedIn") or []:
            embedded_pairs.add(frozenset((cid, str(target))))
        for target in comp.get("mountOn") or []:
            mount_pairs.add((cid, str(target)))
        j_parent = (comp.get("joint") or {}).get("parent")
        if j_parent:
            mount_pairs.add((cid, str(j_parent)))

    # Select only active members + nearby/mounted peers so dry-run stays incremental and fast.
    nearby_ids: set[str] = set(active_set)
    obb_margin = max(0.05, tol * 10.0)
    for aid in active_set:
        if aid not in comps:
            continue
        for pid in built_map:
            if pid in nearby_ids or pid not in comps:
                continue
            if (aid, pid) in mount_pairs or (pid, aid) in mount_pairs:
                nearby_ids.add(pid)
                continue
            if any(
                signed_gap(pa, pb) <= obb_margin
                for pa in comps[aid].get("placements") or []
                for pb in comps[pid].get("placements") or []
            ):
                nearby_ids.add(pid)

    conflicts: list[dict[str, Any]] = []
    if len(nearby_ids) >= 2:
        sub_state = {
            "components": {cid: comps[cid] for cid in nearby_ids if cid in comps},
            "order": sorted(nearby_ids),
            "built": {cid: built_map[cid] for cid in nearby_ids if cid in built_map},
        }
        items, owners, _ = assemble.assembly_items(sub_state)
        if len(items) >= 2:
            with tempfile.TemporaryDirectory(prefix="as_dryrun_mod_") as tmp:
                from ...quality_render import load_scene

                probe_glb = Path(tmp) / "dry_run.glb"
                component_assembly.assemble_components(items, probe_glb, authoring=True)
                scene_owners: list[str] = []
                scene = load_scene(probe_glb, owners=scene_owners, authoring=True, geometry_only=True)[0]
                with mesh_clearance.inspection():
                    clearance = mesh_clearance.measure(scene, scene_owners, high_poly=True)

            pair_dist_by_comp: dict[tuple[str, str], float] = {}
            for row in clearance.get("pairs") or []:
                a, b = row["nodes"]
                ca, cb = owners.get(a), owners.get(b)
                if not ca or not cb or ca == cb:
                    continue
                if ca not in active_set and cb not in active_set:
                    continue
                dist = float(row.get("distance", 0.0))
                for k in ((ca, cb), (cb, ca)):
                    pair_dist_by_comp[k] = min(pair_dist_by_comp.get(k, float("inf")), dist)
                if frozenset((ca, cb)) in embedded_pairs:
                    continue
                cstate = row.get("state")
                pct = row.get("smallerVolumePct")
                if cstate == "contained" or (pct is not None and float(pct) > max_penetration_pct):
                    member = ca if ca in active_set else cb
                    peer = cb if member == ca else ca
                    conflicts.append({
                        "kind": "penetration",
                        "member": member,
                        "peer": peer,
                        "nodes": [a, b],
                        "penetrationPct": round(float(pct), 3) if pct is not None else 100.0,
                        "clearanceState": cstate,
                    })
                elif cstate == "crossing":
                    member = ca if ca in active_set else cb
                    peer = cb if member == ca else ca
                    conflicts.append({
                        "kind": "crossing",
                        "member": member,
                        "peer": peer,
                        "nodes": [a, b],
                        "clearanceState": cstate,
                    })

            # Verify declared mountOn / joint parent seams against measured mesh distance (or OBB fallback).
            for child, host in sorted(mount_pairs):
                if child not in nearby_ids or host not in nearby_ids:
                    continue
                if child not in active_set and host not in active_set:
                    continue
                measured = pair_dist_by_comp.get((child, host))
                if measured is None:
                    gaps = [
                        signed_gap(pa, pb)
                        for pa in comps[child].get("placements") or []
                        for pb in comps[host].get("placements") or []
                    ]
                    measured = min(gaps) if gaps else None
                if measured is not None and measured > tol:
                    member = child if child in active_set else host
                    peer = host if member == child else child
                    conflicts.append({
                        "kind": "mount_gap",
                        "member": member,
                        "peer": peer,
                        "gapM": round(float(measured), 5),
                        "toleranceM": round(tol, 5),
                    })

    summary = []
    for c in conflicts:
        if c["kind"] == "penetration":
            summary.append(
                f"dry-run penetration between {c['member']} and {c['peer']} ({c.get('penetrationPct')}%)"
            )
        elif c["kind"] == "crossing":
            summary.append(f"dry-run surface crossing between {c['member']} and {c['peer']}")
        elif c["kind"] == "mount_gap":
            summary.append(
                f"dry-run mount gap between {c['member']} and {c['peer']} ({c['gapM']}m > {c['toleranceM']}m)"
            )
    return {
        "ok": len(conflicts) == 0,
        "checkedMembers": sorted(active_set),
        "checkedSiblings": sorted(checked_siblings),
        "conflicts": conflicts,
        "summary": summary,
    }


def module_check(state):
    from .plan import asset_type_of

    ctx = gates.context()
    directory = ctx.new_dir()
    drafts = dict(state["drafts"])
    asset_type = asset_type_of(state)
    for cid in _active(state):
        ctx.check_cancelled()
        report = _check_member(drafts[cid], state["members"][cid], state["platform"], asset_type=asset_type)
        corrected = _repair_parting_lines(state, cid, drafts[cid], report) if not report["ok"] else None
        drafts[cid] = corrected or {**drafts[cid], "checks": report}
    dry_run = dry_run_module_contacts(state, drafts) if (state.get("siblingBuilt") or len(drafts) > 1) else None
    if dry_run is not None:
        by_member: dict[str, list[dict[str, Any]]] = {}
        for conflict in dry_run["conflicts"]:
            by_member.setdefault(conflict["member"], []).append(conflict)
        for cid in _active(state):
            checks = dict(drafts[cid].get("checks") or {})
            member_conflicts = by_member.get(cid) or []
            checks["dryRunContacts"] = {
                "ok": not member_conflicts,
                "conflicts": member_conflicts,
                "checkedSiblings": dry_run["checkedSiblings"],
            }
            if member_conflicts:
                issues = list(checks.get("issues") or [])
                faults = list(checks.get("faults") or [])
                for c in member_conflicts:
                    msg = (
                        f"dry-run {c['kind']} with {c['peer']}"
                        + (f" ({c['penetrationPct']}%)" if "penetrationPct" in c else f" (gap={c['gapM']}m)" if "gapM" in c else "")
                    )
                    issues.append(msg)
                    faults.append(surface.fault("dry_run_contacts", msg, "shape"))
                checks["issues"] = issues
                checks["faults"] = faults
                checks["ok"] = False
                checks["score"] = max(0, int(checks.get("score", 10)) - 3 * len(member_conflicts))
            drafts[cid] = {**drafts[cid], "checks": checks}
    previews = _previews(state, drafts, directory)
    if dry_run is not None:
        previews["dryRunContacts"] = dry_run
    return {"drafts": drafts, "previews": previews}


REVIEW = """Independent inspection of a structural module. Look at the real module renders (preview.png:
concept direction, opposite, front, elevated side), original and reference crops. Each view shows ONE complete
prototype of a repeated assembly. Other copies appear only at scene assembly. The preview isolates this
module and shows base colour; judge silhouette, construction, interfaces and finish placement. Do not expect
the neighbouring modules, final lighting or reflections in this pass. Verify each feature against visible
evidence. Score honestly out of 10, using 9+ only for production-quality work. Identify concrete local changes.
For each requested member return score, an ordered string with one Y/N/? per feature (including material),
and a list of corrections each with from='shape'|'mat'|'placement' and what to change. Separate verified
defects from optional refinements. Put only confirmed defects in issues. No for a real defect,
? for occlusion. State a fix for any N. Prefer specific proportions, gaps, omissions and finishes.
Return {"members":{"id":{"score":8.2,"features":"YYN?","issues":[{"from":"shape","what":"..."}]}}}.
"""


def _reviews(raw, lists):
    members = raw.get("members")
    if not isinstance(members, dict) or set(members) != set(lists):
        raise ValueError(f"inspect exactly these members: {list(lists)}")
    reviews = {}
    for cid, checks in lists.items():
        row = members[cid]
        if not isinstance(row, dict) or not isinstance(row.get("issues"), list):
            raise ValueError(f"{cid}: missing review or issues")  # noqa: TRY004 - ask_json retries ValueError
        verdicts = {"Y": "yes", "N": "no", "?": "unsure"}
        flags = str(row.get("features", "")).upper().replace(" ", "")
        if len(flags) != len(checks) or set(flags) - set(verdicts):
            raise ValueError(f"{cid}: features must contain exactly {len(checks)} characters Y/N/?")
        if "N" in flags and not row["issues"]:
            raise ValueError(f"{cid}: explain missing features")
        if any(not isinstance(issue, dict) for issue in row["issues"]):
            raise ValueError("each issue must have from and what")
        checklist = [{"id": item["id"], "present": verdicts[f]} for item, f in zip(checks, flags)]
        reviews[cid] = surface._check_review({**row, "checklist": checklist}, checks)
    return reviews


def _rank(draft):
    checks = draft.get("checks") or {}
    review = draft.get("review") or {}
    return (bool(checks.get("ok")), bool(review.get("accept")), review.get("score", 0), checks.get("score", 0))


def module_review(state):
    from . import assembly_review

    if state["design"].get("reviewMode") == assembly_review.MODE:
        return assembly_review.queue(state)
    ctx = gates.context()
    active = _active(state)
    lists = {cid: surface._checklist(state["members"][cid]) for cid in active}
    payload = {
        cid: {
            "form": state["layout"][cid],
            "features": [i["text"] for i in checks],
            "program": state["drafts"][cid]["checks"]["issues"],
        }
        for cid, checks in lists.items()
    }
    files = {"preview.png": Path(state["previews"]["sheet"]), **_sources_for_cli(state, active)}
    reviews = agent_step.ask_json(
        "inspect_module",
        REVIEW + compact({"palette": state["design"]["palette"], "members": payload}),
        files=files,
        check=lambda x: _reviews(x, lists),
        cli=state.get("cli"),
        fresh_reviewer=True,
        output_schema=_module_review_schema(active),
    )
    best = dict(state.get("best") or {})
    corrections = {}
    history = list(state.get("history") or [])
    for cid in active:
        candidate = {**state["drafts"][cid], "review": reviews[cid], "renders": state["previews"]}
        if cid not in best or _rank(candidate) > _rank(best[cid]):
            best[cid] = candidate
        else:
            best[cid] = {**best[cid], "attempts": candidate["attempts"]}
        winner = best[cid]
        review = winner["review"]
        fixes = list(winner["checks"]["issues"])
        fixes += [i["what"] for i in review["corrections"] if i["from"] != "placement"]
        if not review["accept"] and not review["corrections"]:
            fixes.extend(
                [r["text"] for r in review["checklist"] if r["present"] == "no"]
                or ["resolve the visible shape defects that lowered the score"]
            )
        if fixes:
            corrections[cid] = fixes
        history.append(
            {
                "member": cid,
                "round": state["round"],
                "sha256": candidate["sha256"],
                "review": reviews[cid]["score"],
                "checks": candidate["checks"]["ok"],
                "accepted": winner["sha256"] == candidate["sha256"],
            }
        )
    # Visual suggestions need the whole assembly for context. Permit one
    # immediate repair of a broken member, sharing the parent's retry limit.
    urgent = {}
    for cid, problems in corrections.items():
        part = best[cid]
        review = part["review"]
        hard = (
            not part["checks"]["ok"]
            or review["score"] < surface.REVIEW_GATE
            or any(item["present"] == "no" for item in review["checklist"])
        )
        retry = (
            not state["members"][cid].get("assemblyRevision")
            and state["round"] == 1
            and part["attempts"] <= assemble._max_rework()
        )
        if hard and retry:
            urgent[cid] = problems
        elif hard and part["attempts"] > assemble._max_rework():
            ctx.doubt(
                {
                    "componentId": cid,
                    "nodeId": "module_review",
                    "tried": part["attempts"],
                    "what": " / ".join(problems)[:320],
                }
            )
    preview = state["previews"]
    if any(best[cid]["sha256"] != state["drafts"][cid]["sha256"] for cid in active):
        preview = _previews(state, best, ctx.new_dir())
        best = {key: {**part, "renders": preview} for key, part in best.items()}
    return {"best": best, "drafts": best, "previews": preview, "corrections": urgent, "history": history}


def route_module_review(state):
    return "module_shape" if state.get("corrections") else "__end__"


def module_output(state):
    best = state.get("best") or {}
    preview = (state.get("previews") or {}).get("hero")
    patch = state.get("palettePatch") or {}
    return {
        "parts": best,
        "renders": {"iso_color": preview},
        "failed": not bool(best),
        **({"palettePatch": patch} if patch else {}),
    }
