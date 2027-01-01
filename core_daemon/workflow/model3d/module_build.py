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

from ... import ai, component_assembly, finish_layers, solid_model, solid_ops, solid_surfaces, stage_quality
from ...i18n import tr
from ...solid_surfaces import export_glb
from ...store import Problem
from .. import gates, inputs, procs
from . import assemble, inspection, module_lods, plan, sheet_camera, surface
from .module_plan import MASTER_DENSITY, MASTER_TILE_SIZE, compact
from .state import ConceptSource, modelling_brief


class ModuleState(TypedDict, total=False):
    moduleId: str
    members: dict
    design: dict
    assetType: str
    siblingBuilt: dict
    palettePatch: dict
    finishLocks: dict[str, list]
    repaint: dict[str, list]
    layout: dict
    conceptPath: str
    conceptSource: ConceptSource
    measurement: dict[str, Any]
    prompt: str
    pictures: list
    overlayPath: str | None
    assemblyComparison: str
    circled: list
    camera: dict
    platform: str
    round: int
    drafts: dict
    best: dict
    corrections: dict
    retainedViews: list[str]
    previews: dict
    history: list


CONTEXT = """You build one structural module of the 3D asset in the concept image. Other modules are built independently
from the same design. Geometry added on a neighbour's behalf appears twice. A dependency image is a verified output,
shown as drawing, rendered mesh, and silhouette comparison. Only the members in required are assigned to you.
Each assigned member is a LOCAL prototype
centred on the origin. The program makes the copies, placements, pivots, motion, UVs, textures and levels of detail. The answer is
data: there are no scripts and no file calls. The finished asset is compared with the concept.
"""

_SOLID = """A solid is
["kind","finish",cx,cy,cz,w,h,d,options?]. All 6 numbers are PERCENT of the member's full X,Y,Z size.
The nominal box is -50 to +50 on every axis. +Y up, +Z front. yaw from the layout is applied later.
The complete set is centred on its combined bounds then scaled on each axis to the envelope.
Changing an extreme point can shift and rescale all operations. A finish is a key in the palette.
Two coplanar surfaces in the same place flicker, because the graphics card cannot tell which of them is in front.
"""
_BUILD = """This is the high-poly source. The game mesh is derived from it later: relief that the game mesh loses is baked into its normal map.
A member has to touch what its mountOn names; that contact is measured. clearanceBoxes maps neighbouring moving nodes to swept
[worldMin,worldMax] metre bounds, including descendants: what stands in them outside a mounted bearing collides with the moving
part, and that is measured too, along the whole range.
"""
_KINDS = """kind box: bevel=0..49 percent of shortest edge; cut=0..49 percent of shorter cross-section axis, for clipped corners. At 50 the
opposite edges would meet.
cylinder: n=side count from 3, an odd one becomes the next even one, bevel optional. tube adds hole=0.1..99.9 percent inner diameter.
loft: rings array from bottom to top. Each is [height,width,depth,du,dv] in % of THIS solid, -50 is its bottom and +50 its top.
Width/depth are full sizes above 0, 100 is full extent; offsets optional. A loft can taper to a tiny ring, not to a point.
A loft is rectangular with optional cut, or round if n is given. With outline and optionally endOutline (two convex polygons,
matching corners in the same order) its contour changes from one to the other. Each ring can also append a sixth value, absolute
roll in degrees. interpolate="linear" goes straight from ring to ring, "smooth" passes through each ring in a curve without
bulging beyond it. bands always corresponds to authored gaps.
prism: outline=[[u,v],...] simple polygon (-50..50) in cyclic order, extruded along axis. No crossing edges, 3 points or more,
no duplicate endpoint. A concave outline cannot have a hole or an inset.
rod is different: ["rod","finish",x1,y1,z1,x2,y2,z2,diameter,options?]. Endpoints in member coordinates,
diameter as % of shortest member dimension, computed circular in real metres.
options are one JSON object, omit defaults. axis="y" (u=X v=Z), "x" (u=Y v=Z), "z" (u=X v=Y).
rotate=[rx,ry,rz] local degrees about the solid centre before arraying. cap and rim are finish ids for
end caps and bevel bands. smooth=true/false. mirror="x" adds a copy across member x=0. array=[count,dx,dy,dz]
includes original, deltas in member %. Count is the FIRST number. radial=["y",count] repeats about member origin.
The number of solids, copies, points, rings and steps is free. One part holds as many faces as there is memory for.
"""
_LAYOUT = """detail=0..3 says how soon the game mesh and the distant levels lose this solid: 3 first, 0 last.
The layout copies are [x,y,z,w,h,d,yaw,mirrorX,imageBox] in WORLD metres. A yaw triple means
[yaw,pitch,roll] about local Y,X,Z degrees, already applied by assembly: a lean that the copy has there is not built again.
For the referenceCopy, imageAxes lists the three projected displacements [dx,dy] from the negative
to the positive end of the local X,Y,Z axes, in thousandths of the FULL image (right,down).
They already include the copy's rotations and mirror.
When imageAxesError is present these are estimates common to several camera fits. Each error is
the largest offset of that axis vector across the fits in the same units; smaller slopes cannot be read from them.
The whole camera estimate is provisional in this case.
faceEvidence estimates the visible local box faces of the reference copy using the depth-tested layout.
Each face gives [median sRGB hex, light P10, P90, optional accents [hex,cx,cy,cz,w,h,d] in local %].
These are lit observations with shadows and neighbours in them, not paint values.
pivotLocal is where the member turns, in member %.
For your representative copy, bearingLocal gives [child pivot,axis line] on the host and hostBoundsLocal
gives the [min,max] envelopes of your supports. Both are in YOUR local percentages. An envelope is a box around the support:
its corners can be empty.
"""
_OPTIONS = """More options. Angles are degrees.
* Rectangular corners=[r0,r1,r2,r3] are independent rounded radii in % of the shorter section, starting at
  (-u,-v) around the perimeter, instead of cut. bevelEnds=[bottom,top] replaces bevel on straight bodies.
* inset raises or sinks nested steps on the positive cap of a convex closed form. Each row is [width%,depth%,rise%],
  optionally followed by the wall finish alone or by the wall finish and two offsets [finish,offsetU%,offsetV%].
  Offsets and sizes refer to the original cap. Rise is a percentage of the solid length, added to the previous step.
  A step has to lie within its parent. rotate turns the cap. cap sets the floor finish.
* bend=[angleU,angleV] bends the axis towards the signed u and v directions. At a combined magnitude of 360 degrees
  the two ends meet. twist rotates the end about that axis. taper=[width%,depth%] scales the end.
* difference=[solid,...] subtracts solids in the SAME member coordinates before host rotation. Each cutter can use the
  normal shape options, including loft rolls, sweep sections, radial, array, mirror or curve copies. These copies
  are subtracted together. No nested cuts, scatter or weld groups. The cutter's finish lines the opening. The host
  and the cutters count together against the part face memory limit. Disconnected or sub-precision geometry can
  leave folded or degenerate faces at the intersection.
* fracture=[count,depth%,seed] cuts irregular planes. Depth is a percentage of the extent along each plane normal.
* A finish colours the surface itself. bands gives one finish key or null per gap between consecutive
  loft rings or sweep sections. On sectioned solids except rods, facets gives four finish keys or nulls
  for walls facing local +u,+v,-u,-v, or eight entries including the intervening diagonal sectors.
  For a sweep, u follows the width and v the depth of the initial contour. Sectors remain attached as
  the profile bends, changes dimensions and turns. A null band uses facets, then the base finish.
* ["sweep","finish",[[x,y,z],...],width,depth,options?] follows a path with true mitred corners. Width,
  depth in % of shortest MEMBER dimension. n makes it round, cut boxed, outline gives a convex section.
  bendRadius in those units rounds corners of the path. Bends have to fit on their spans without folding the inside wall.
  For a uniform section the actual bend radius must exceed 1.001 times half the width-depth diagonal
  (half the larger diameter with n). Short adjacent spans can reduce the requested radius.
  Optional up=[0,1,0] orients section depth on the first span.
  Optional sections=[[distance%,width%,depth%,roll],...] changes the profile along the path. Distance is arc length after
  rounding, strictly increasing from 0 to 100 to cover the whole path. Width and depth are positive percentages of this
  sweep's width and depth, then roll turns that section around the tangent in degrees. Roll is absolute and can span turns.
  interpolate="linear" (default) or "smooth" controls how these values change between sections.
  To close a loop, repeat its first path point exactly as the final point. The seam is welded without caps, so first and
  last section dimensions must match, and their rolls differ by whole turns or zero.
* weldGroup is a non-negative integer local to this member. Only operations assigned the same number are welded.
  Each shell, including each copy, needs a partner with matching complete quad faces wound in the opposite direction.
  Shared faces disappear and edge vertices are welded. Quad UV charts and vertex positions are preserved apart
  from arithmetic roundoff at zero (float64 epsilon times the maximum absolute coordinate in the group).
  One welded shell uses one smooth setting. Gaps, different end tessellations and partial overlaps cannot be welded.
* curve=[count,[x,y,z],[x,y,z],...] spaces copies along a path with local X tangent. The solid's own place is then relative to
  the path: near local 0 it lies on it.
  scatter is an object with on (an earlier solid's index) and count. It samples that solid's surface by area, weighted
  by alignment to normal (default [0,1,0], zero vector disables directional weighting). Local +Y points out.
  A local offset moves the copies in or out. seed selects the random sequence.
  "auto" spreads the centres over the available faces.
  Numeric spacing is a hard minimum in % of the entire support's longest span, even for a small cap.
  tilt, spin, scale variation (%) and spacing are optional.
"""

_OPTIONS += ("For sweep, only these options and the shared weldGroup are implemented: "
             + ", ".join(sorted(solid_ops.SWEEP_OPTIONS)) + ". cut, outline and n are mutually exclusive.\n")
LOCAL_OPERATIONS = _SOLID + _KINDS + _OPTIONS
OPERATIONS = _SOLID + _BUILD + _KINDS + _LAYOUT + _OPTIONS
CREATE = 'Output {"members":{"member_id":[solid,solid,...]}} for each required new member.\n'
BUILD = CONTEXT + CREATE + OPERATIONS

PATCH_FIELDS = """A patch is {"edit":{"index":fields},"replace":{"index":solid},"remove":[index],"append":[solid]}.
edit changes the named fields of a solid. Allowed fields are finish,cx,cy,cz,w,h,d (rod uses x1,y1,z1,x2,y2,z2,diameter,
sweep uses path,width,depth) and individual option names. null removes an option. A solid of another kind is a replace.
Keys in previous are the exact operation indices. For identical field edits on several operations, use a
comma-separated index key such as "1,3,5". An index can only be edited, replaced or removed once. Leave out what is unused.
"""

_REVISE_BASE = """The members in previous exist. You change them by patches; what a patch does not name stays as it is.
fix says what is to change. assembly_comparison.png, when supplied, has the concept on the left and the last assembly on the
right; circled images show what the person circled on the last assembly; previous_unit images show the member alone.
Visible-copy statistics pool the first surfaces in the concept view. Their values include lighting and occlusion, so they are not
the colours of a finish. A gap that shows a neighbour belongs to the neighbour when it is the neighbour that is out of place.
A finishOnly member accepts edits to finish, rim, cap, bands and facets.
"""
REVISE = _REVISE_BASE + solid_surfaces.patch_format() + """
Conflicting values for a shared key cannot be applied together.
For a surface correction limited to palette parameters, omit the unmodified member's patch. At least one altered key
must be used by that member. The physical checks and material comparison run on the actual GLB after the change.
Its shape, placement, detail, and count are settled, and an answer that changes them is refused.
Return {"patches":{"member_id":patch},"palettePatch":{"finish_id":parameters}}.
""" + PATCH_FIELDS


def _fixed_palette(state, active):
    return bool(active) and all(state["members"][cid].get("finishAccess") == "fixed" for cid in active)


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


def _changes(old, patch, *, palette_edit=False):
    if isinstance(patch, dict):
        unknown = set(patch) - {"edit", "replace", "remove", "append"}
        if unknown:
            raise ValueError(f"Unexpected patch fields {sorted(unknown)}. Allowed: edit, replace, remove, append.")
    if (
        not isinstance(patch, dict)
        or (not patch and not palette_edit)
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
                raise ValueError(f"duplicate edit index {key!r}")
            edit[key] = updates
    remove = patch.get("remove", [])
    if any(type(i) is not int or not 0 <= i < len(old) for i in remove) or len(set(remove)) != len(remove):
        raise ValueError(f"invalid removal index in {remove}: use each original index in [0, {len(old)}) once")
    if repeated := set(edit) & set(replace):
        raise ValueError(f"Indices {sorted(repeated)} occur in both edit and replace. Use each original index once.")
    kept = {str(i) for i in range(len(old)) if i not in remove}
    if unknown := (set(edit) | set(replace)) - kept:
        raise ValueError(f"Invalid edit or replace indices {sorted(unknown)}. Use the original indices in "
                         f"[0, {len(old)}) excluding removed indices {remove}. Only edit accepts grouped indices.")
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
    if updated == old and not palette_edit:
        raise ValueError("the repair has no changes")
    return updated


OPERATION_DISPLACEMENT = (
    "\noperationPercentPerWorldMM times a world displacement column [dx,dy,dz] in millimetres "
    "gives local XYZ operation deltas in percentage points for this instance at the current fit. "
    "Changing the envelope recalculates the fit.\n"
)


FRAME_GUIDE = (
    "constructionFrame measures how the previous operations fit their envelope. For each local axis, "
    "fitted fraction from the centre = originFraction + scale * operation coordinate in percent / 100. "
    "The fit is recalculated after edits.\n"
)


def attach_geometry(files, folder, recipe, digest):
    """Expose the same indexed operations for corrections on a projection or a finished mesh."""
    from ... import shared_files

    document = {"previous": dict(enumerate(recipe["solids"])), "sizeMetres": recipe["size"],
                "finishes": list(recipe["palette"]), "fields": PATCH_FIELDS, "operations": OPERATIONS}
    files["geometry.json"] = folder / "geometry.json"
    shared_files.write_text(files["geometry.json"], json.dumps(document, ensure_ascii=False, allow_nan=False))
    return {"sha256": digest, "solids": recipe["solids"]}


def _dimensions(row):
    c = row["component"]
    contract = row.get("contract") or {}
    size = (contract.get("bounds") or {}).get("sizeYUp")
    if size is None:
        return plan.representative(c)["sizeYUp"]
    # V1 checkpoints stored only six decimals. Recover the original input
    # only for the same board and a reproducible V1 serialization.
    if (contract.get("schemaVersion") == 1 and c.get("placements")
            and contract.get("id") == c["id"] and contract.get("sheetSha256")
            and contract["sheetSha256"] == (row.get("sheet") or {}).get("sha256")):
        original = plan.representative(c)["sizeYUp"]
        if [round(float(x), 6) for x in original] == size:
            return original
    return size


def _sources(state, active):
    previous = {}
    for cid in active:
        draft = (state.get("drafts") or {}).get(cid)
        prior = state["members"][cid].get("previous") or {}
        if draft is not None:
            previous[cid] = inspection.read_recipe(cid, draft)["solids"]
        elif prior.get("constructionPath") or prior.get("backend") == "procedural":
            previous[cid] = inspection.read_recipe(cid, prior, with_model=True)["solids"]
    return previous


def _drawing_sources(state, active, previous):
    """Offer a verified primary board only on the first construction of its own component."""
    from . import sheets

    drawings = {}
    for cid in active:
        row = state["members"][cid]
        sheet = row.get("sheet") or {}
        if (cid in previous or row.get("previous") or row.get("assemblyRevision") or "draftSource" not in sheet
                or sheet.get("baseline") or sheet.get("given") or row.get("start") not in (None, "shape")):
            continue
        recipe = sheets._verify_file(sheet, cid)
        contract = row.get("contract")
        if ((contract is not None and (contract.get("id") != cid or contract.get("sheetSha256") != sheet["sha256"]
                                       or (contract.get("bounds") or {}).get("sizeYUp") is None))
                or not sheets.accepted(sheet, row["component"], sheets._source(state))
                or recipe["size"] != sheets.size_of(row["component"]) or recipe["size"] != _dimensions(row)):
            raise Problem(422, tr("部件 {id} 的四视图与当前设计不符，请重新生成", id=cid),
                          code="WORKFLOW_SHEET_UNVERIFIED")
        drawings[cid] = recipe["solids"]
    return drawings


def _drawing_reference(state, cid, previous):
    """An accepted projection is useful as a read-only reference during a later local correction."""
    from . import sheets

    row = state["members"][cid]
    sheet = row.get("sheet") or {}
    if (cid not in previous or row.get("start") != "shape" or not row.get("comparison")
            or not sheet.get("draftSource") or sheet.get("baseline") or sheet.get("given")):
        return {}
    recipe = sheets._verify_file(sheet, cid)
    # A placement revision can change the assembled dimensions. The parent
    # checks placement provenance and binds the original board in the contract.
    contract = row.get("contract") or {}
    if (sheet.get("componentId") != cid or not sheets.verified(sheet, row["component"])
            or contract.get("id") != cid or contract.get("sheetSha256") != sheet["sha256"]):
        raise Problem(422, tr("部件 {id} 的四视图与当前设计不符，请重新生成", id=cid),
                      code="WORKFLOW_SHEET_UNVERIFIED")
    if recipe["solids"] == previous[cid]:
        return {}
    return {"projectionReference": {"size": recipe["size"], "solids": recipe["solids"]}}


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
    frame = component_assembly.placement_basis(place)
    result = {}
    pivot = assemble._placement_pivot(comp, place)
    if pivot is not None:
        local = np.linalg.solve(frame, np.asarray(pivot) - centre) * 100
        result["pivotLocal"] = local.round(2).tolist()
    result.update(_project_axes(centre, frame, camera))
    return result


def _material_review(row):
    report = (row.get("previous") or {}).get("viewReview") or {}
    return bool(row.get("start") == "mat" and report.get("passed") is False and report.get("faults")
                and all(item["fix"] == "mat" for item in report["faults"]))


def _finish_only(row, previous):
    return bool(
        previous
        and row.get("start") == "mat"
        and (row.get("assemblyRevision") or _material_review(row))
        and (((row.get("previous") or {}).get("checks") or {}).get("ok")
             or _contacts_only(row.get("previous") or {}))
    )


def _contacts_only(part):
    """The source still matches and all the failures were measured between components."""
    checks = part.get("checks") or {}
    contacts = checks.get("dryRunContacts") or {}
    if (checks.get("ok") is not False
            or checks.get("failedMetrics") != [] or not contacts.get("conflicts")
            or not part.get("sha256") or not part.get("constructionSha256") or checks.get("source") != _check_source(part)):
        return False
    # Verify the full structured evidence, including the absence of unrelated issues.
    expected = with_contacts({}, contacts["conflicts"], contacts.get("checkedSiblings", []))
    return all(checks.get(k) == expected[k] for k in ("issues", "faults", "dryRunContacts"))


def locked_contact_faults(row, part):
    return _finish_only(row, row.get("previous")) and _contacts_only(part)


def misplaced(state, cid, part):
    """An exported mesh fits its assigned box. No local edit can bridge two separated boxes."""
    from ...assembly_constraints import signed_gap

    if not _contacts_only(part):
        return False
    components = state["components"] if "components" in state else _components_from_layout(state)
    for conflict in part["checks"]["dryRunContacts"]["conflicts"]:
        if conflict["kind"] != "mount_gap" or conflict["member"] != cid:
            return False
        peer = conflict["peer"]
        a, b = components.get(cid), components.get(peer)
        if not a or not b or not a.get("placements") or not b.get("placements"):
            return False
        if not any(other in (own.get("mountOn") or []) or (own.get("joint") or {}).get("parent") == other
                   for own, other in ((a, peer), (b, cid))):
            return False
        tolerance = conflict.get("toleranceM")
        if (type(tolerance) not in (int, float) or not 0 <= tolerance < conflict["gapM"]
                or not all(signed_gap(pa, pb) > tolerance for pa in a["placements"] for pb in b["placements"])):
            return False
    return True


def pending_finish(cid, row, prior, part):
    """Keep an independently verifiable finish as a draft. Assembly faults still block approval."""
    from .geometry_cache import mesh_digest

    if (prior.get("accepted") or (prior.get("viewReview") or {}).get("passed") is not False
            or prior.get("sha256") == part.get("sha256") or not locked_contact_faults(row, part)):
        return False
    previous = row["previous"]
    if any(not prior.get(k) or prior[k] != previous.get(k) for k in ("sha256", "constructionSha256")):
        return False

    if part.get("geometrySourceSha256") == prior["sha256"]:
        # Verify the actual output buffers even if another worker reported a new placement
        # fault. Recompiling the design here cannot establish what went into either GLB.
        for source in (prior, part):
            inspection.read_recipe(cid, source, with_model=True)
        return inspection.static_layout(Path(prior["glbPath"])) == inspection.static_layout(Path(part["glbPath"]))

    def fingerprint(source):
        recipe = inspection.read_recipe(cid, source, with_model=True)
        return mesh_digest(module_lods.detail_shells(recipe), include_finishes=False)

    return fingerprint(prior) == fingerprint(part)


def _task_layout(state, active):
    from . import module_plan

    return module_plan.task_layout(state["layout"], state["members"], active)


def _interface_peers(state, row):
    """Only a returned shape with a previously checked, explicit dependency can lose its verified fit."""
    from . import part_views

    previous = row.get("previous") or {}
    review = previous.get("viewReview") or {}
    contacts = (previous.get("checks") or {}).get("dryRunContacts") or {}
    assembly_edit = row.get("assemblyPatch") and review.get("passed") is True
    returned = (review.get("passed") is False and review.get("faults")
                and any(f["fix"] == "shape" for f in review["faults"])
                and row.get("request") == part_views.feedback(review["faults"]))
    if row.get("start") != "shape" or not (assembly_edit or returned) or contacts.get("ok") is not True:
        return {}
    siblings = state.get("siblingBuilt") or {}
    return {cid: siblings[cid] for cid in row["component"].get("dependsOn") or []
            if cid in (row.get("dependencyViews") or {}) and cid in contacts.get("checkedSiblings", ())
            and cid in siblings}


def _finish_boards(state, active):
    """A current PBR board already includes every reference angle and the actual GLB."""
    if state.get("corrections") or state.get("drafts") or not active:
        return False
    for cid in active:
        row = state["members"][cid]
        prior = row.get("previous") or {}
        review = prior.get("viewReview") or {}
        if (not row.get("comparison") or not review.get("studio") or not _material_review(row)
                or not _finish_only(row, prior) or not prior.get("constructionPath")
                or row.get("orbitPictures") or (row.get("sheet") or {}).get("baseline")):
            return False
    return True


def _camera_request(row, report):
    """After an assembly revision, distinguish the camera's own subsequent correction."""
    return (not row.get("assemblyRevision")
            or bool(row.get("fromComparison") and row["fromComparison"] == report.get("comparisonSha256")))


def _assembly_source(cid, row, previous):
    from . import part_views

    proposal = row["assemblyPatch"]
    prior = row.get("previous") or {}
    if (not isinstance(proposal, dict) or not proposal.get("shapePatch")
            or proposal.get("componentId") != cid or row["component"]["id"] != cid
            or not row.get("assemblyRevision") or row["assemblyRevision"] != proposal.get("assemblyRevision")
            or row.get("request") != proposal.get("request") or row.get("start") != "shape"
            or row.get("circled") or row.get("orbitPictures") or row.get("finishTransfer")
            or prior.get("backend") != "procedural" or not row.get("comparison")
            or (prior.get("checks") or {}).get("ok") is not True
            or not prior.get("sha256") or proposal.get("modelSha256") != prior["sha256"]
            or not prior.get("constructionSha256") or proposal.get("shapeSourceSha256") != prior["constructionSha256"]):
        raise assemble._review_changed()
    if not part_views.previous_report(row)["passed"]:
        raise part_views._missing(cid)
    recipe, _ = inspection.finish_recipe(cid, prior)
    if recipe["solids"] != previous.get(cid):
        raise assemble._review_changed()
    return recipe


def _reviewed_shape(ctx, state, active, previous):
    """Replace only the design call for each bound proposal. Every delivery gate still runs."""
    from . import part_views

    if state.get("round") or state.get("corrections") or state.get("circled"):
        return {}
    retrying = gates.retrying()
    selected = {}
    for cid in active:
        row = state["members"][cid]
        prior = row.get("previous") or {}
        paint = None
        if "assemblyPatch" in row:
            recipe = _assembly_source(cid, row, previous)
            if any(key not in (prior.get("finishIds") or ()) or state["design"]["palette"].get(key) != value
                   for key, value in row["assemblyPatch"].get("sharedFinishes", {}).items()):
                raise assemble._review_changed()
            if retrying:
                continue  # Explicit retry asks for a fresh design after a failed compilation.
            patch = row["assemblyPatch"]["shapePatch"]
            paint = row["assemblyPatch"].get("palettePatch")
        else:
            if (retrying or not (prior.get("viewReview") or {}).get("shapePatch") or row.get("start") != "shape"
                    or not row.get("comparison") or state.get("finishLocks") or row.get("orbitPictures")
                    or row.get("circled") or row.get("finishTransfer") or cid not in previous):
                continue
            report = part_views.previous_report(row)
            kinds = {f["fix"] for f in report["faults"]}
            if (not _camera_request(row, report) or "shape" not in kinds or kinds - {"shape", "mat"}
                    or row.get("request") != part_views.feedback(report["faults"])):
                continue
            if not prior.get("constructionSha256") or report.get("shapeSourceSha256") != prior["constructionSha256"]:
                raise part_views._missing(cid)
            recipe, used = inspection.finish_recipe(cid, prior)
            if recipe["solids"] != previous[cid]:
                raise part_views._missing(cid)
            # A sibling may have published an unrelated private finish since
            # this board was rendered. Check the actual bindings on both meshes.
            current = solid_surfaces.validate_palette(state["design"]["palette"])
            if any(recipe["palette"][key] != current.get(key) for key in used):
                continue
            patch = report["shapePatch"]
            if "mat" in kinds:
                paint = report.get("palettePatch")
                if paint and report.get("finishScope") != "local":
                    raise part_views._missing(cid)
                if not paint and not part_views.rebinds_finish(patch):
                    continue
        if paint and (row.get("finishAccess") != "local" or not isinstance(paint, dict)
                      or not paint.keys() <= set(prior.get("finishIds") or ())):
            raise part_views._missing(cid)
        ctx.check_cancelled()
        try:
            data = {"patches": {cid: patch}}
            if paint:
                data["palettePatch"] = paint
            answer = _validate_answer(data, state, [cid], {cid: previous[cid]}, shape_source=recipe)
            if answer[cid]["solids"] == previous[cid]:
                raise ValueError("The proposed operations are unchanged.")
        except ValueError as exc:
            ctx.doubt({"nodeId": "module_shape", "componentId": cid, "tried": 1,
                       "what": tr("部件 {id} 的局部造型修改未通过校验，已交给建模步骤修正。{reason}",
                                  id=cid, reason=str(exc))})
            continue
        selected[cid] = answer[cid]
        ctx.log(tr("已采用整机复核提出的局部造型修改，将重新渲染复查。") if "assemblyPatch" in row
                else tr("已采用逐角复核提出的局部造型修改，将重新渲染复查。"))
    return selected


def _reviewed_finishes(state, active, previous):
    """Use a complete, consistent decision from the current boards without a second design call."""
    from . import part_views

    if state.get("round") or gates.retrying() or not _finish_boards(state, active):
        return {}
    changes = {}
    base = solid_surfaces.validate_palette(state["design"]["palette"])
    for cid in active:
        row = state["members"][cid]
        report = part_views.previous_report(row)
        patch = report.get("palettePatch")
        if (not patch or row.get("circled") or row.get("request") != part_views.feedback(report["faults"])
                or not _camera_request(row, report) or row.get("finishTransfer")):
            return {}
        source, used = inspection.finish_recipe(cid, row["previous"])
        if used.intersection(state.get("finishLocks") or {}):
            return {}
        if (not isinstance(patch, dict) or not patch.keys() <= used
                or set(solid_surfaces.palette_changes(source["palette"], patch)) != patch.keys()):
            raise part_views._missing(cid)
        for key, value in patch.items():
            if (base.get(key) != source["palette"][key] or key in changes and changes[key] != value):
                return {}  # The design step receives the proposals and the current palette.
            changes[key] = value
    return _validate_answer({"palettePatch": changes}, state, active, previous)


def _finish_instructions(state, active, previous):
    from . import part_views, surface_map

    required = {}
    for cid in active:
        row = state["members"][cid]
        report = part_views.previous_report(row)
        required[cid] = {
            "comparison": f"comparison_{cid}.png",
            **({"reviewProposal": report["palettePatch"]} if report.get("palettePatch") else {}),
            **({"conceptCrop": f"crop_{cid}.png"} if row["component"].get("cropPath") else {}),
            "rows": list(report["views"]),
            "fix": row["request"],
            "details": row["component"]["details"],
            "finishOnly": True,
            "size": _dimensions(row),
            "previous": dict(enumerate(previous[cid])),
            **({"readings": f"readings_{cid}.json"} if report.get("surfaceReadings") else {}),
        }
    instruction = (
        "Revise the finishes of the assigned 3D prototypes. Each comparison row starts with the approved reference "
        "and then the actual GLB under studio lighting. Later columns are diagnostics. "
        "The previous solids are indexed in local space. Each entry begins with its kind and finish ID. "
        "Only surface assignments and palette values can change. Geometry and UVs are verified unchanged. "
        'Return {"palettePatch":{"finish_id":parameters},"patches":{"member_id":{"edit":{"index":fields}}}}. '
        "Omit unused sections. Fields for edits are finish, cap, rim, bands and facets. "
        "Supply one decision per changed finish across the listed members. Each member must be affected by a "
        "palette change or an assignment edit. " + solid_surfaces.patch_format()
    )
    if any("readings" in v for v in required.values()):
        instruction += "\n" + surface_map.READINGS
    instruction += inspection.tile_facts({cid: state["members"][cid]["previous"] for cid in active})
    return instruction + modelling_brief(state) + compact({
        "style": state["design"]["style"], "palette": state["design"]["palette"], "required": required,
    })


def _shape_context(state, active, required, previous, ctx, files):
    """Keep a geometry revision focused on its own visible bindings and current operations."""
    from ... import shared_files

    palette = state["design"]["palette"]
    if ctx is None or files is None or not _fixed_palette(state, active) or set(active) != set(previous):
        return palette, ""
    used = set()
    for cid in active:
        member = state["members"][cid]
        part = (state.get("drafts") or {}).get(cid) or member.get("previous") or {}
        if not part.get("finishIds") or member.get("start") != "shape":
            return palette, ""
        recipe, bound = inspection.finish_recipe(cid, part)
        if recipe["solids"] != previous[cid] or not bound.issubset(palette):
            raise Problem(422, tr("无法核对部件 {id} 的材质和建模记录，请重新生成该部件", id=cid),
                          code="WORKFLOW_BAD_SELECTION")
        used.update(bound)
    originals = {cid: row.pop("projectionReference") for cid, row in required.items() if "projectionReference" in row}
    if not originals and len(used) == len(palette):
        return palette, ""
    path = ctx.new_dir() / "shape_reference.json"
    shared_files.write_text(path, compact({"palette": palette, "projectionReference": originals}))
    files[path.name] = path
    note = ("The inline palette contains the finishes currently bound to the assigned surfaces. "
            "shape_reference.json contains the complete palette. ")
    if originals:
        note += ("Its projectionReference maps component IDs to the original operations used to render the "
                 "approved drawings. Their indices are independent of previous. Edits address previous only. ")
    return {k: v for k, v in palette.items() if k in used}, note + "\n"


def _instructions(state, active, previous, drawings=None, *, ctx=None, files=None):
    from . import part_views

    if _finish_boards(state, active):
        return _finish_instructions(state, active, previous)
    required = {}
    for cid in active:
        row = state["members"][cid]
        comp = row["component"]
        correction = (state.get("corrections") or {}).get(cid)
        extra = sheet_camera.attach({}, row.get("sheet") or {}, cid)
        required[cid] = {
            "size": _dimensions(row),
            "details": comp["details"],
            "referenceCopy": plan.representative(comp)["id"],
            **({"fourViews": f"views_{cid}.png"} if (row.get("sheet") or {}).get("path") else {}),
            **({"extraViews": extra, "extraCameras": {key: sheet_camera.EXTRA[key] for key in extra}} if extra else {}),
            **({"drawingMethod": row["sheet"]["drawingMethod"]} if (row.get("sheet") or {}).get("drawingMethod") else {}),
            **({"surfaceReference": source} if (source := sheet_camera.surface_reference(row.get("sheet") or {})) else {}),
            **({"referenceRole": "original before editing; the requested changes take precedence"}
               if (row.get("sheet") or {}).get("baseline") else {}),
            **({"dependencies": {name: f"dependency_{name}.png" for name in row["dependencyViews"]}}
               if row.get("dependencyViews") else {}),
            **({"fitCheckedAgainst": list(peers)} if (peers := _interface_peers(state, row)) else {}),
            **({"comparison": f"comparison_{cid}.png"} if row.get("comparison") else {}),
            **({"finishOnly": True} if _finish_only(row, previous.get(cid)) else {}),
            **_drawing_reference(state, cid, previous),
            **_local_frame(comp, state["camera"]),
            "fix": correction or row.get("request"),
            **({"originalRequest": row["request"]} if correction and row.get("request") else {}),
        }
        if cid in previous:
            source = (state.get("drafts") or {}).get(cid)
            if source is None:
                source = row.get("previous") or {}
            if frame := source.get("constructionFrame"):
                required[cid]["constructionFrame"] = frame
                if "scale" in frame:
                    required[cid]["operationPercentPerWorldMM"] = component_assembly.operation_displacement(
                        plan.representative(comp), frame)
    palette, palette_note = _shape_context(state, active, required, previous, ctx, files)
    view = {
        k: state["camera"][k]
        for k in ("azimuthDeg", "elevationDeg", "fovDeg", "roll", "ambiguous")
        if k in state["camera"]
    }
    creation = ('For new IDs without drawings, supply {"members":{"member_id":[solid,solid,...]}}.\n'
                if drawings else CREATE)
    instruction = CONTEXT + creation + OPERATIONS
    indexed = {cid: dict(enumerate(rows)) for cid, rows in previous.items()}
    if previous:
        instruction = CONTEXT + OPERATIONS + (
            _REVISE_BASE + PATCH_FIELDS + "The assigned change concerns shape. Finish values are fixed. "
            "Return patches on previous. No palettePatch is accepted.\n" if _fixed_palette(state, active) else REVISE)
        instruction += inspection.tile_facts({cid: state["members"][cid].get("previous") for cid in active
                                              if cid not in (state.get("drafts") or {})})
        if any("constructionFrame" in row for row in required.values()):
            instruction += FRAME_GUIDE
        if any("operationPercentPerWorldMM" in row for row in required.values()):
            instruction += OPERATION_DISPLACEMENT + "The instance is referenceCopy.\n"
        if any("projectionReference" in row for row in required.values()):
            instruction += (
                "projectionReference contains the original solids used to render this member's approved views. "
                "Its indices are independent. Edits address only the current solids in previous.\n"
            )
        if any("fitCheckedAgainst" in row for row in required.values()):
            instruction += (
                "fitCheckedAgainst lists previously fitted dependencies whose geometry and placements are fixed "
                "during this revision. The assembly test measures intersections and declared mounting gaps on the "
                "actual meshes. A camera observation does not change the stated dimensions or joint locations.\n"
            )
        if set(active) - previous.keys():
            instruction += "Include a members map only for required IDs absent from previous. " + creation
        else:
            instruction += "All members already exist. Return only patches for the required IDs.\n"
    if drawings:
        instruction += (
            "\nFor each ID in drawings, its approved four-view operations are available as an optional starting point. "
            'Choose exactly one source per ID: a complete entry in members, or {"drawingPatches":{"member_id":patch}}. '
            "An explicit empty patch {} keeps that drawing's operations. Other patches address the indices in drawings. "
            "These operations are compiled at high resolution with the assigned materials, UVs and textures. "
            "The result is inspected against the brief, concept, interfaces and all approved views.\n"
        )
        if not previous:
            instruction += PATCH_FIELDS
    if local := [cid for cid in active if state["members"][cid].get("finishAccess") == "local"]:
        instruction += ("\nFinish edits for these members are local to their own surfaces. "
                        "Other components retain the shared values: " + compact(local) + "\n")
    assigned_sheets = {cid: state["members"][cid].get("sheet") for cid in active}
    instruction += part_views.projection_guidance(assigned_sheets)
    instruction += part_views.opposite_guidance(assigned_sheets)
    return instruction + palette_note + modelling_brief(state) + compact(
        {
            "module": state["moduleId"],
            "required": required,
            "camera": view,
            "style": state["design"]["style"],
            "palette": palette,
            "layout": _task_layout(state, active),
            "previous": indexed,
            **({"drawings": {cid: dict(enumerate(rows)) for cid, rows in drawings.items()}} if drawings else {}),
        }
    )


def _invalid_rows(recipe, first, reason):
    """Collect independent failures in one repair instruction. Run this extra
    pass only on rejection, and never expand a whole array just to diagnose it.
    Combined safety limits and scatter dependencies need the full compiler.
    """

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
            and {"scatter", "fracture", "difference", "weldGroup"}.intersection(row[-1])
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
            errors.append({"index": i, "reason": str(exc), "operation": row})
    return errors


def patch_schema(*, local_finish=False):
    """The same indexed operations are used during design and whole-model inspection."""
    fields = {
        "edit": {"type": "object", "additionalProperties": {"type": "object"}},
        "replace": {"type": "object", "additionalProperties": {"type": "array"}},
        "remove": {"type": "array", "items": {"type": "integer"}},
        "append": {"type": "array", "items": {"type": "array"}},
    }
    if local_finish:
        fields["palettePatch"] = solid_surfaces.patch_schema()
    return {"type": "object", "properties": fields, "additionalProperties": False}


def _module_shape_schema(active: list[str], previous: dict[str, Any], drawings=None) -> dict[str, Any]:
    missing_prev = [cid for cid in active if cid not in previous]
    props: dict[str, Any] = {
        "members": {
            "type": "object",
            "additionalProperties": {"type": "array"},
        },
        "patches": {"type": "object", "additionalProperties": patch_schema()},
        "palettePatch": solid_surfaces.patch_schema(),
    }
    schema: dict[str, Any] = {"type": "object", "properties": props, "additionalProperties": False}
    if drawings:
        props["drawingPatches"] = props["patches"]
        schema["anyOf"] = [{"required": [name]} for name in ("members", "drawingPatches")]
    elif not previous:
        schema["required"] = ["members"]
    elif not missing_prev:
        schema["anyOf"] = [{"required": ["patches"]}, {"required": ["palettePatch"]}]
    return schema


def _edited_snapshot(source, patch, solids, palette):
    """Preserve the snapshot's construction version, frame dimensions and texture sampling."""
    if source.get("geometrySha256"):
        # A sealed source must replay exactly before producing a new, unsealed revision.
        module_lods.detail_shells(source)
    recipe = {**source, "solids": solids, "palette": palette}
    recipe.pop("geometrySha256", None)
    if source.get("resolutions") and patch.get("remove"):
        removed = set(patch["remove"])
        retained = (str(i) for i in range(len(source["solids"])) if i not in removed)
        recipe["resolutions"] = {str(i): source["resolutions"][key] for i, key in enumerate(retained)
                                 if key in source["resolutions"]}
    return recipe


def _validate_answer(raw, state, active, previous, drawings=None, *, from_drawings=frozenset(), shape_source=None):
    if "palettePatch" in raw and _fixed_palette(state, active):
        raise ValueError("Finish values are fixed for this shape revision. Return only the geometry patches.")
    unknown_top = set(raw) - {"members", "patches", "palettePatch"}
    if drawings:
        unknown_top.discard("drawingPatches")
    if unknown_top:
        allowed = ["members", "patches", "palettePatch"] + (["drawingPatches"] if drawings else [])
        raise ValueError(f"unexpected fields in module answer: {sorted(unknown_top)}. Allowed: {allowed}. "
                         f"Assigned component IDs: {list(active)}. Omit unused fields.")
    made, patches = raw.get("members", {}), raw.get("patches", {})
    if not isinstance(made, dict) or not isinstance(patches, dict):
        raise ValueError("members and patches must be maps")  # noqa: TRY004 - `ai.ask` sends a ValueError back
    selected = raw.get("drawingPatches", {})
    if (not isinstance(selected, dict) or set(selected) - set(drawings or {})
            or set(selected).intersection(previous) or set(selected).intersection(made)):
        raise ValueError("drawingPatches must refer only to supplied drawings, once per member")
    if selected:
        from_drawings = frozenset(selected)
        made = {**made, **{cid: (list(drawings[cid]) if patch == {} else _changes(drawings[cid], patch))
                           for cid, patch in selected.items()}}

    base_palette = solid_surfaces.validate_palette(state["design"]["palette"])
    raw_palette_patch = raw.get("palettePatch")
    palette_changed_keys: set[str] = set()
    if "palettePatch" in raw:
        from . import assembly_review

        patched_entries = assembly_review.checked_finishes(
            raw, base_palette, state.get("finishLocks") or {},
            lambda reply: _validate_answer(reply, state, active, previous, drawings,
                                           from_drawings=from_drawings),
        )
        effective_palette = solid_surfaces.validate_palette({**base_palette, **patched_entries})
        palette_changed_keys = {
            k for k, v in patched_entries.items() if base_palette.get(k) != v
        }
        if raw_palette_patch and not palette_changed_keys:
            raise ValueError("palettePatch has no effective changes")
    else:
        effective_palette = base_palette

    finish_only_ids = {cid for cid in active if _finish_only(state["members"][cid], previous.get(cid))}
    palette_only = {cid for cid in active if palette_changed_keys and cid in previous
                    and (cid in finish_only_ids or _material_review(state["members"][cid]))}
    omitted = palette_only - made.keys() - patches.keys()
    covered = set(made) | set(patches) | omitted
    if set(made) & set(patches) or covered != set(active) or set(patches) - set(previous):
        raise ValueError(f"supply exactly these members once: {list(active)}")
    for cid in active:
        if cid in finish_only_ids and cid in patches and not (cid in palette_only and patches[cid] == {}):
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
            else _changes(previous[cid], patches[cid], palette_edit=cid in palette_only)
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
                "density": MASTER_DENSITY,
                "tileSize": MASTER_TILE_SIZE,
                "constructionVersion": module_lods.CONSTRUCTION_VERSION,
                **({"drawingSourceSha256": row["sheet"]["draftSource"]["sha256"]} if cid in from_drawings else {}),
            }
            if shape_source is not None:
                if (len(active) != 1 or cid not in patches or shape_source["solids"] != previous[cid]
                        or shape_source.get("purpose") != "highpoly" or shape_source.get("size") != recipe["size"]):
                    raise ValueError("This correction requires the original high-poly operations and dimensions.")
                recipe = _edited_snapshot(shape_source, patches[cid], solids, effective_palette)
            elif (cid in patches and cid not in finish_only_ids and not state.get("corrections")
                  and row.get("finishAccess") in ("fixed", "local")
                  and (row.get("previous") or {}).get("constructionPath")):
                # A design worker can author the same indexed patch as a reviewer.
                # Preserve the sampling on the original operations in either path.
                source = inspection.read_recipe(cid, row["previous"], with_model=True)
                if source["solids"] != previous[cid]:
                    raise ValueError(f"{cid}: the construction changed since the patch was requested")
                if source.get("purpose") == "highpoly" and source["size"] == recipe["size"]:
                    recipe = _edited_snapshot(source, patches[cid], solids, effective_palette)
            if cid in finish_only_ids:
                # Preserve the construction frame and tessellation of older
                # masters as well. A finish key can affect rod welding.
                from .geometry_cache import mesh_digest

                original = row["previous"]
                if (solids == previous[cid] and original.get("backend") == "procedural" and original.get("finishIds")
                        and not state.get("corrections")):
                    verified, used = inspection.finish_recipe(cid, original)
                    if verified["solids"] == solids:
                        if not used.issubset(effective_palette) or not used.intersection(palette_changed_keys):
                            raise ValueError("finishOnly must change an actual surface")
                        if not any(verified["palette"][key] != effective_palette[key] for key in used):
                            raise ValueError("finishOnly must change an actual surface")
                        output[cid] = {**verified, "palette": effective_palette}
                        continue
                prior = inspection.read_recipe(cid, original) if original.get("constructionPath") else {}
                for field in ("size", "density", "tileSize", "constructionVersion", "resolutions", "drawingSourceSha256"):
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
                used = {f for shell in shells for f in shell.finishes}
                if (shape_source is not None and "assemblyPatch" not in row
                        and any(shape_source["palette"].get(key) != base_palette.get(key) for key in used)):
                    raise ValueError(f"{cid}: a finish referenced by the proposed geometry changed after review")
                if row.get("finishAccess") == "fixed" and used.intersection(palette_changed_keys):
                    raise ValueError(f"{cid}: the approved finishes are fixed for this shape revision")
                if row.get("finishAccess") == "local" and len(active) == 1 and not palette_changed_keys <= used:
                    raise ValueError(f"{cid}: each local finish must still be bound after the shape change")
                if cid in palette_only and solids == previous[cid] and not any(
                        palette_changed_keys.intersection(shell.finishes) for shell in shells):
                    raise ValueError(f"{cid}: palettePatch must change a finish used on the member")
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
            payload = {"members": {k: v for k, v in fixed.items() if k not in locked and k not in omitted}, "patches": locked}
            if raw_palette_patch is not None:
                payload["palettePatch"] = raw_palette_patch
            return _validate_answer(payload, state, active, previous, from_drawings=from_drawings)

        task = (
            BUILD + "\nCorrect only these invalid solid operations. Retain their intended shape and finish. "
            'Return {"repair":{"member_id":{"index":single_corrected_solid}}}. '
            "Use the exact decimal indices shown. No whole members or unrelated changes. "
            + compact({"problems": failures, "finishes": list(effective_palette)})
        )
        reasons = [f"{cid}: {problem['reason']}" for cid, issues in failures.items() for problem in issues]
        raise ai.Repair("\n".join(reasons), task, restore)
    for cid, recipe in output.items():
        if cid in previous and recipe["solids"] != previous[cid]:
            _check_revised_fit(state, cid, recipe)
    return output


def _returned_contours(ctx, state, active, files):
    """Measure the exact rejected geometry once, apart from the shared-finish decision."""
    from . import part_views

    if state.get("corrections") or state.get("drafts"):
        return ""
    evidence = {}
    for cid in active:
        row = state["members"][cid]
        previous = row.get("previous") or {}
        report = previous.get("viewReview") or {}
        faults = report.get("faults") or []
        if (row.get("start") != "shape" or row.get("assemblyRevision") or report.get("passed") is not False
                or not any(item["fix"] == "shape" for item in faults)
                or row.get("request") != part_views.feedback(faults) or not row.get("comparison")):
            continue
        part_views.previous_report(row)
        path = ctx.new_dir() / f"geometry_{cid}.png"
        model = {key: previous[key] for key in ("glbPath", "sha256")}
        result = part_views.geometry_evidence(ctx, cid, row["sheet"], model, path)
        files[path.name] = path
        outlines = {}
        for view, record in result["contours"].items():
            name = record["file"]
            files[name] = path.with_name(name)
            outlines[view] = name
        evidence[cid] = {"comparison": path.name, "views": outlines}
    if not evidence:
        return ""
    return ("\nMeasured outlines of the returned mesh. Each view JSON contains separate reference and model "
            "loops in panel pixels, their bounding boxes, and the current camera plane in GLB coordinates. "
            "The masks are fitted independently. Pixel positions do not measure depth or absolute drawing size. "
            "These files describe the submitted version, not a new design. " + compact(evidence) + "\n")


def _sources_for_cli(state, active):
    files = {"concept.png": Path(state["conceptPath"])}
    if _finish_boards(state, active):
        for cid in active:
            row = state["members"][cid]
            files[f"comparison_{cid}.png"] = Path(row["comparison"])
            if crop := row["component"].get("cropPath"):
                files[f"crop_{cid}.png"] = Path(crop)
            if reading := row["previous"]["viewReview"].get("surfaceReadings"):
                files[f"readings_{cid}.json"] = Path(reading["path"])
        return files
    # Required drawings take priority over optional crops and previews.
    for cid in active:
        path = (state["members"][cid].get("sheet") or {}).get("path")
        if path:
            files[f"views_{cid}.png"] = Path(path)
        row = state["members"][cid]
        sheet_camera.attach(files, row.get("sheet") or {}, cid)
        for prerequisite, image in (row.get("dependencyViews") or {}).items():
            files[f"dependency_{prerequisite}.png"] = Path(image)
        if row.get("comparison"):
            files[f"comparison_{cid}.png"] = Path(row["comparison"])
        for name, view in (state["members"][cid].get("orbitPictures") or {}).items():
            files[name] = Path(view)
    # A new worker has no history of the preceding assembly. Show the
    # actual failed revision and one sheet per unit, not every instance.
    comparison = state.get("assemblyComparison")
    if comparison and Path(comparison).is_file():
        files["assembly_comparison.png"] = Path(comparison)
    elif state.get("overlayPath") and Path(state["overlayPath"]).is_file():
        files["layout.png"] = Path(state["overlayPath"])
    files.update({f"circled_{number}.png": Path(path) for number, path in enumerate(state.get("circled") or [], 1)})
    if not state.get("previews"):
        for cid in active:
            row = state["members"][cid]
            if row.get("comparison"):
                continue
            prior = row.get("previous") or {}
            sheet = (prior.get("renders") or {}).get("sheet")
            if sheet and Path(sheet).is_file() and Path(sheet) not in files.values():
                files[f"previous_unit_{cid}.png"] = Path(sheet)
    for cid in active:
        path = state["members"][cid]["component"].get("cropPath")
        if path and Path(path).is_file():
            files[f"crop_{cid}.png"] = Path(path)
    return files


def _prior_attempts(state, cid):
    row = state["members"][cid]
    if not row.get("assemblyRevision"):
        return 0
    return int((row.get("previous") or {}).get("attempts") or 0)


def _active(state):
    return list(state.get("corrections") or state["members"])


def compile_member(recipe, stage, *, prepared=None, shells=None):
    """Use identical topology, material coordinates and export settings for trials and delivery."""
    if shells is None:
        shells = module_lods.detail_shells(recipe)
    data = export_glb(
        shells, recipe["palette"], stage=stage,
        texels_per_metre=recipe["density"], tile_size=recipe.get("tileSize", 256), prepared=prepared,
    )
    return data, shells


def _compile_stage(state, stage, recipes=None):
    ctx = gates.context()
    folder = ctx.new_dir()
    drafts = dict(state.get("drafts") or {})
    for i, cid in enumerate(_active(state)):
        ctx.check_cancelled()
        if cid in state.get("retainedViews", ()) and not state.get("corrections"):
            continue
        draft = dict(drafts.get(cid) or {})
        if recipes:
            path = folder / f"design_{i}.json"
            path.write_text(compact(recipes[cid]), encoding="utf-8")
            draft = {"constructionPath": str(path), "constructionSha256": plan._file_sha(path)}
        recipe = inspection.read_recipe(cid, draft)
        row = state["members"][cid]
        previous = row.get("previous") or {}
        same_shape = False
        bindings = row.get("finishBindings") or {}
        if (row.get("start") == "mat" and previous.get("backend") == "procedural"
                and previous.get("finishIds") and not state.get("corrections")):
            source = inspection.read_recipe(cid, previous, with_model=True)
            bound = {**source, "solids": solid_surfaces.rebind_solids(source["solids"], bindings)}
            same_shape = {k: v for k, v in bound.items() if k != "palette"} == {
                k: v for k, v in recipe.items() if k != "palette"}
        if bindings and not same_shape:
            raise Problem(422, tr("所选材质与当前部件的表面不匹配，请重新选择"), code="WORKFLOW_BAD_SELECTION")
        if same_shape and stage == "shape":
            # The maps stage reads the verified master itself. A shape-only preview is not an input.
            drafts[cid] = draft
            continue
        prepared = {}
        shells = None
        versions = (state.get("design") or {}).get("materialVersions")
        if stage == "maps" and versions:
            from ... import material_tiles
            # The shared palette can contain many other workers' finishes. Only open maps
            # that the exact geometry being exported uses, including local slot changes.
            if same_shape:
                used = {bindings.get(k, k) for k in previous["finishIds"]}
            else:
                shells = module_lods.detail_shells(recipe)
                used = {k for shell in shells for k in shell.finishes}
            selected = {k: versions[k] for k in used if k in versions}
            prepared = material_tiles.read_maps(ctx.store, selected, recipe["palette"],
                                                recipe.get("tileSize", 256), recipe["density"])
        if same_shape and stage == "maps":
            data = solid_surfaces.repaint_glb(Path(previous["glbPath"]), source, recipe, previous["finishIds"],
                                               bindings=bindings, prepared=prepared)
            draft["geometrySourceSha256"] = previous["sha256"]
            if "constructionFrame" in previous:
                draft["constructionFrame"] = previous["constructionFrame"]
            finishes = sorted(bindings.get(key, key) for key in previous["finishIds"])
            triangles = previous["triangles"]
        else:
            data, shells = compile_member(recipe, stage, prepared=prepared, shells=shells)
            draft["constructionFrame"] = solid_model.construction_frame(shells, recipe["size"])
            finishes = sorted({finish for shell in shells for finish in shell.finishes})
            triangles = sum(2 * len(s.faces) for s in shells)
        path = folder / f"member_{i}.glb"
        path.write_bytes(data)
        draft[stage + "Path"] = str(path)
        if stage == "maps":
            if versions:
                draft["materialVersions"] = {k: versions[k]["version"] for k in finishes if k in prepared}
            digest = hashlib.sha256(data).hexdigest()
            if "uvRepair" in draft and draft["uvRepair"]["candidateSha256"] != digest:
                raise Problem(422, tr("无法核对部件 {id} 的材质和建模记录，请重新生成该部件", id=cid),
                              code="WORKFLOW_BAD_SELECTION")
            draft.update(
                glbPath=str(path),
                sha256=digest,
                backend="procedural",
                materials={"palette": recipe["palette"]},
                finishIds=finishes,
                attempts=previous["attempts"] if same_shape and state.get("repaint") else _prior_attempts(state, cid) + state["round"],
                triangles=triangles,
            )
            # Count a surface-only attempt only after repaint_glb has verified
            # and copied the actual geometry and UVs. A requested mat edit
            # that rebuilt a mesh is not evidence of an unchanged shape.
            if row.get("assemblyRevision") and previous.get("attempts"):
                transfers = previous.get("finishOnlyAttempts", 0)
                if same_shape and not state.get("repaint"):
                    transfers += 1
                if transfers:
                    draft["finishOnlyAttempts"] = transfers
        drafts[cid] = draft
    return {"drafts": drafts}


def _transfers(state, active):
    """Apply only the reviewer's already decided shared changes to their other bound faces."""
    if state.get("corrections"):
        return {}
    result = {}
    for cid in active:
        row = state["members"][cid]
        keys = row.get("finishTransfer")
        if not keys:
            continue
        recipe, used = inspection.finish_recipe(cid, row["previous"])
        palette = state["design"]["palette"]
        if (row.get("start") != "mat" or row.get("request") or not row.get("assemblyRevision")
                or not set(keys) <= used.intersection(palette)):
            raise Problem(422, tr("所选材质与当前部件的表面不匹配，请重新选择"), code="WORKFLOW_BAD_SELECTION")
        updated, _ = solid_surfaces.apply_palette_patch(recipe["palette"], {k: palette[k] for k in keys})
        result[cid] = {**recipe, "palette": updated}
    return result


def _approved_drafts(ctx, state, drawings, *, newly_bound=()):
    """Try the designer's verified operations first. The resulting high mesh has no review yet."""
    from . import assembly_review

    if ((state.get("design") or {}).get("reviewMode") != assembly_review.MODE
            or state.get("round") or state.get("corrections")):
        return {}
    selected = {}
    for cid, operations in drawings.items():
        if gates.retrying() and cid not in newly_bound:
            continue
        row = state["members"][cid]
        if (not row.get("contract") or row.get("request") or row.get("circled")
                or row.get("previous") or row.get("assemblyRevision") or state.get("circled")):
            continue
        ctx.check_cancelled()
        try:
            result = _validate_answer({"drawingPatches": {cid: {}}}, state, [cid], {}, {cid: operations})
        except ValueError as exc:
            # Operations valid for the draft can fail at final resolution. Keep the source in the
            # regular design assignment, and expose the failed trial instead of accepting the draft.
            ctx.doubt({"nodeId": "module_shape", "componentId": cid, "tried": 1,
                       "what": tr("部件 {id} 的草稿无法直接生成高模，已交给建模步骤修正。{reason}", id=cid, reason=str(exc))})
            continue
        selected[cid] = result[cid]
    return selected


def module_shape(state):
    """One answer for all modules of the round. It is kept, so that a try that ends while they are built does not ask again; when they
    cannot be built the next try asks for others."""
    ctx = gates.context()
    active = _active(state)
    if any(state["members"][cid].get("start") == "mesh" for cid in active):
        from . import mesh_repair

        recipes = mesh_repair.recipes(state, active)
        if set(recipes) != set(active):
            raise Problem(422, tr("任务参数无效"), code="WORKFLOW_BAD_SELECTION")
        return {**_compile_stage(state, "shape", recipes), "round": 1}
    if state.get("repaint"):
        # A person took the exact finish values shown on the approval bar.
        # Keep the source operations, frame, UVs and construction version.
        recipes = {}
        for cid in active:
            recipe, used = inspection.finish_recipe(cid, state["members"][cid]["previous"])
            changes = solid_surfaces.palette_changes(recipe["palette"], state["repaint"])
            if not used.intersection(changes):
                raise Problem(422, tr("部件 {id} 没有用到要修改的材质", id=cid), code="WORKFLOW_BAD_SELECTION")
            palette, _ = solid_surfaces.apply_palette_patch(recipe["palette"], state["repaint"])
            recipes[cid] = {**recipe, "palette": palette}
        return {**_compile_stage(state, "shape", recipes), "round": 1}
    resumed = {"retainedViews": []} if state.get("retainedViews") else {}
    # A dispatch saved before the drawing completed can still have an explicit
    # empty slot. Revalidate the actual board before the first compilation.
    newly_bound = {}
    for cid in active:
        member = state["members"][cid]
        contract = member.get("contract")
        if member.get("sheet") and not member.get("previous") and contract:
            bound = plan.bind_pending_sheet(state, contract, member["component"], member["sheet"])
            if bound is not contract:
                newly_bound[cid] = {**member, "contract": bound}
    if newly_bound:
        resumed["members"] = {**state["members"], **newly_bound}
        state = {**state, "members": resumed["members"]}
    if gates.retrying() and not state.get("round") and not state.get("corrections"):
        from . import material_recheck

        original = state["members"]
        state, retained = material_recheck.on_retry(ctx, state)
        active = [cid for cid in active if cid not in retained]
        # Retrying without new review evidence must produce the same checkpoint as a first run.
        if retained:
            resumed["retainedViews"] = retained
        if state["members"] != original:
            resumed["members"] = state["members"]
        if not active:
            return {**resumed, "drafts": state["drafts"], "round": 1}
    from . import seam_repair

    transfers = _transfers(state, active)
    active = [cid for cid in active if cid not in transfers]
    repaired, evidence = seam_repair.candidates(ctx, state, active)
    active = [cid for cid in active if cid not in repaired]
    previous = _sources(state, active)
    supplied = _drawing_sources(state, active, previous)
    reused = _approved_drafts(ctx, state, supplied, newly_bound=newly_bound) if supplied else {}
    reused.update(_reviewed_shape(ctx, state, [cid for cid in active if cid not in reused], previous))
    snapshot_inputs = {cid: previous[cid] for cid in reused if cid in previous}
    active = [cid for cid in active if cid not in reused]
    # A joint assignment may contain an executable edit and a separate design request.
    # Do not expose the already settled operation arrays to the remaining conversation.
    previous = {cid: previous[cid] for cid in active if cid in previous}
    if active and (finishes := _reviewed_finishes(state, active, previous)):
        ctx.log(tr("已采用逐角复核给出的材质修改，保留网格和 UV，将重新渲染复查。"))
        reused.update(finishes)
        active = []
    drawings = {cid: supplied[cid] for cid in active if cid in supplied}
    recipes = {}
    if active:
        files = _sources_for_cli(state, active)
        if state.get("previews") and set(active) == set(state["members"]):
            files["previous_preview.png"] = Path(state["previews"]["sheet"])
        given = inputs.add_to_question(ctx.store, state.get("pictures"), files)
        task = f"modules:{int(state.get('round') or 0)}"
        if drawings:
            identities = {cid: [state["members"][cid]["sheet"]["draftSource"]["sha256"],
                                state["members"][cid].get("contract")] for cid in drawings}
            task += ":" + hashlib.sha256(compact(identities).encode()).hexdigest()
        if repaired or reused:
            task += ":" + hashlib.sha256(compact(active).encode()).hexdigest()
        asked = ai.task_for(ctx, task)
        constraints = ("\nUser-locked finish values (unchangeable): " + compact(state["finishLocks"])
                       if state.get("finishLocks") and not _fixed_palette(state, active) else "")

        def build_recipes():
            from . import module_trials

            description = _instructions(state, active, previous, drawings, ctx=ctx, files=files) + constraints + given
            description += _returned_contours(ctx, state, active, files)
            schema = _module_shape_schema(active, previous, drawings)
            if _fixed_palette(state, active):
                schema["properties"].pop("palettePatch")
                schema.pop("anyOf", None)
                schema["required"] = ["patches"]

            def validate(data):
                return _validate_answer(data, state, active, previous, drawings)

            boards = {cid: state["members"][cid].get("sheet") for cid in active}
            if all(boards.values()) and any(not _finish_only(state["members"][cid], previous.get(cid)) for cid in active):
                trials = module_trials.Trials(ctx, boards, validate)
                description += trials.reopen(asked, description, files)
                schema["properties"]["selectedTrial"] = {"type": "string"}
                if "required" in schema:
                    schema["anyOf"] = [{"required": schema.pop("required")}]
                if "anyOf" in schema:
                    schema["anyOf"].append({"required": ["selectedTrial"]})
                return ai.ask(ctx, description + module_trials.GUIDE, trials.answer, files=files, schema=schema,
                              agent=True, tool_session=(module_trials.ACTION, trials)).value
            return ai.ask(ctx, description, validate, files=files, schema=schema, agent=True).value

        recipes = ctx.kept(asked, build_recipes)
        # A joint design may have waited for a separate proposal for some time.
        # Verify the immutable inputs again before publishing the combined result.
        for cid in snapshot_inputs:
            row = state["members"][cid]
            if "assemblyPatch" in row:
                _assembly_source(cid, row, snapshot_inputs)
            else:
                from . import part_views

                part_views.previous_report(row)
                inspection.read_recipe(cid, row["previous"], with_model=True)
    recipes = {**reused, **recipes}
    if supplied:
        _drawing_sources(state, list(supplied), previous)
        for cid in supplied:
            if "drawingSourceSha256" in recipes[cid]:
                ctx.log(tr("{id} 的高模沿用已审核草稿的造型操作，成品将单独渲染和复核。", id=cid))
    try:
        built = _compile_stage({**state, **resumed}, "shape", {**recipes, **repaired, **transfers})
    except (ValueError, Problem):
        if active:
            ai.refuse(ctx, asked)
        raise
    for cid, repair in evidence.items():
        built["drafts"][cid]["uvRepair"] = repair
    update: dict[str, Any] = {**built, **resumed, "round": int(state.get("round") or 0) + 1}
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


# Revision 1 lacked tile applicability and optical checks. Revision 2 did not retain metric identifiers.
CHECK_VERSION = 4


def _check_source(part):
    return {"version": CHECK_VERSION, "modelSha256": part["sha256"], "constructionSha256": part["constructionSha256"]}


def _check_member(cid, draft, row, platform, *, asset_type: str = "rigid_assembly"):
    glb = Path(draft["glbPath"])
    recipe = inspection.read_recipe(cid, draft)
    size = _dimensions(row)
    from ...motion_edit import _load_glb
    from .deliver_steps import _measure_glb_mesh_stats

    physical = _measure_glb_mesh_stats(glb)
    topology = stage_quality.check_topology(glb, high_poly=True, require_closed=asset_type != "cutout_foliage")
    uv = stage_quality.check_uvs(glb, platform="pc")
    problems = []
    failed_metrics = []
    metrics = {}
    for tag, result in (("topology", topology), ("uv", uv)):
        for test in result["checks"]:
            if not test["passed"] and not test.get("advisory"):
                problems.append(f"{tag}: {test['name']} {test['detail']}")
                failed_metrics.append([tag, test["name"]])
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
        for extension, expected in finish_layers.optics(params).items():
            if extension not in doc.gltf.get("extensionsUsed", ()) or mat.get("extensions", {}).get(extension) != expected:
                problems.append(f"{name}: GLB {extension} differs from the surface design")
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
    # The independent tests reopen these two files. Do not attach their result to a changed input.
    inspection.read_recipe(cid, draft, with_model=True)
    return {
        "source": _check_source(draft),
        "failedMetrics": failed_metrics,
        "ok": not problems,
        "issues": problems,
        "score": max(0, 10 - 3 * len(problems)),
        "metrics": metrics,
        "faults": [surface.fault("module", p, "shape") for p in problems],
    }


def _fitted_contacts(state, cid, part):
    """A dry run predates assembly fitting. Require fresh evidence on both the joined GLB and the parts."""
    report = state.get("interfaces") or {}
    if (not _contacts_only(part) or report.get("ok") is not True or report.get("clearanceStatus") != "ready"
            or report.get("sendBacks") or not (state.get("assembly") or {}).get("procedural")):
        return None
    components = assemble._active(state)
    items, owners, missing = assemble.assembly_items(state)
    if missing or len(items) < 2:
        return None
    for problem in part["checks"]["dryRunContacts"]["conflicts"]:
        peer = problem["peer"]
        if (problem.get("member") != cid or peer not in components or peer == cid
                or problem.get("kind") not in {"mount_gap", "penetration", "crossing"}):
            return None
        matches = [c for c in report.get("interfaceChecks", ()) if set(c["pair"]) == {cid, peer}]
        if not matches or not all(c.get("ok") is True and c.get("gapM") is not None
                                  and c.get("clearanceState") in {"clear", "touching", "penetrating"}
                                  and {owners.get(n) for n in c.get("nodes", ())} == {cid, peer} for c in matches):
            return None
        if problem.get("nodes") and not any(set(c["nodes"]) == set(problem["nodes"]) for c in matches):
            return None
        if problem["kind"] == "mount_gap" and not all(
                c.get("contactRequired") and c["gapM"] <= problem["toleranceM"] for c in matches):
            return None
    members = {k: {"component": comp} for k, comp in components.items()}
    from ...store import file_digest

    for k in components:
        source = state["built"][k]
        if not source.get("sha256") or file_digest(Path(source["glbPath"])) != source["sha256"]:
            raise assemble._review_changed()
    evidence = {}
    check = dry_run_module_contacts({"members": members, "corrections": {cid: []}}, {cid: part},
                                    sibling_built=state["built"], evidence=evidence)
    if (not check["ok"] or evidence.get("status") != "ready"
            or set(check["checkedSiblings"]) != set(components) - {cid}):
        return None
    return {"conflicts": [], "checkedSiblings": check["checkedSiblings"]}


def renew_checks(state, ctx):
    """Revisit failed technical tests from a known earlier contract before the next whole-model review."""
    from . import assembly_review

    updates, contracts = {}, None
    for cid, component in assemble._active(state).items():
        part = (state.get("built") or {}).get(cid) or {}
        checks = part.get("checks") or {}
        if part.get("backend") != "procedural" or checks.get("ok") is not False:
            continue
        # Only the original complete module reports lacked a source tag. Unknown checks stay blocking.
        fitted = _fitted_contacts(state, cid, part)
        if not fitted and "source" in checks and (not part.get("sha256") or not part.get("constructionSha256")
                                   or checks["source"] not in [{**_check_source(part), "version": v} for v in (2, 3)]):
            continue
        if (not {"topology", "uv"} <= (checks.get("metrics") or {}).keys()
                or not checks.get("faults") or any(f.get("id") not in {"module", "dry_run_contacts"} for f in checks["faults"])):
            continue
        contacts = fitted or checks.get("dryRunContacts")
        if not contacts and any(f["id"] == "dry_run_contacts" for f in checks["faults"]):
            continue
        ctx.check_cancelled()
        if contracts is None:
            contracts = plan._part_contracts(state)
        member = {"component": component, "contract": contracts.get(cid)}
        report = _check_member(cid, part, member, state["platform"], asset_type=plan.asset_type_of(state))
        if contacts is not None:
            report = with_contacts(report, contacts["conflicts"], contacts["checkedSiblings"])
        # Preserve the exact drawings and angle verdicts. The changed technical facts must go back to
        # the assembly reviewer, even if a legacy acceptance was recorded against the same GLB.
        old = {k: part[k] for k in ("checks", "review", "accepted") if k in part}
        updates[cid] = {**part, "checks": report, "accepted": False,
                        "review": {"pending": True, "mode": assembly_review.MODE},
                        "checkHistory": [*(part.get("checkHistory") or []), old]}
    return updates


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


@procs.span("render")
def _previews(state, drafts, out):
    components = {cid: r["component"] for cid, r in state["members"].items()}
    items, _, missing = assemble.assembly_items({"components": components, "built": drafts})
    if missing:
        raise ValueError(f"missing member: {missing}")
    combined = out / "module.glb"
    visible = _prototype_items(components, items)
    component_assembly.assemble_components(visible, combined)
    cam = state["camera"]
    az, el = float(cam.get("azimuthDeg", 35)), float(cam.get("elevationDeg", 26))
    from ...inspection_rays import Inspector

    inspector = Inspector(combined)
    hero = out / "prototype.png"
    frame = inspector.frame(az, el, size=640)
    Image.fromarray(frame.rgba).save(hero)
    sheet = Image.new("RGB", (2 * 448, 2 * 448), (241, 241, 243))
    for i, (a, e) in enumerate(((az, el), (az + 185, 15), (0, 6), (90, 48))):
        frame = inspector.frame(a, e, size=448)
        sheet.paste(assemble._on_white(frame.rgba), (i % 2 * 448, i // 2 * 448))
    path = out / "review.png"
    sheet.save(path)
    progress = {}
    if cam.get("image") and cam.get("target") and cam.get("distance"):
        # Keep every explicitly bound copy in the whole object's frame.
        # Empty regions show no synthetic geometry and never enter the checks.
        from . import reference_fit

        all_components = _components_from_layout(state)
        known = {**(state.get("siblingBuilt") or {}), **drafts}
        available, bound, pending = assemble.assembly_items({"components": all_components, "built": known})
        with tempfile.TemporaryDirectory(dir=out) as temporary:
            partial = Path(temporary) / "partial.glb"
            component_assembly.assemble_components(available, partial)
            scene = Inspector(partial, texture_side=640)
        size = np.asarray(cam["image"]["aspect"], dtype=float)
        w, h = np.maximum(1, np.rint(640 * size / max(size))).astype(int)
        eye, rays = reference_fit._rays(np.asarray(cam["target"]), reference_fit.camera_values(cam), (w, h))
        hit = scene._tree.hit(np.broadcast_to(eye - scene.anchor, rays.shape), rays)
        # The same neutral clay light as the geometry inspection. Missing members
        # remain transparent. Keep the module's own full-resolution hero alongside.
        from ...quality_render import Frame, _unit
        mask = (hit["primID"] >= 0).reshape(h, w)
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., 3] = mask * 255
        right, up, eye_axis = reference_fit._basis(cam["azimuthDeg"], cam["elevationDeg"])
        normals = np.zeros((h, w, 3), np.float32)
        n = _unit(hit["Ng"][mask.ravel()] @ np.column_stack([right, -up, eye_axis]))
        normals[mask] = n * np.where(n[:, 2:] < 0, -1, 1)
        cover = out / "progress.png"
        Image.fromarray(Frame(rgba, np.zeros_like(mask), normals).clay()).save(cover)
        progress = {"progressPath": str(cover), "bound": bound, "pending": [c for c in pending if c not in known],
                    "missing": [c for c in pending if c in known]}
    return {
        **progress,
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
    change = _parting_lines(inspection.read_recipe(cid, draft))
    if not change:
        return None
    recipe, edits = change
    one = {**state, "corrections": {cid: report["issues"]}}
    try:
        made = _compile_stage(one, "shape", {cid: recipe})
        candidate = _compile_stage({**one, **made}, "maps")["drafts"][cid]
        verified = _check_member(cid, candidate, state["members"][cid], state["platform"])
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
                "id": info["instanceIds"][idx] if "instanceIds" in info else f"{cid}_{idx + 1}",
                **({"jointParent": info["parents"][idx]} if "parents" in info else {}),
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


def _check_revised_fit(state, cid, recipe):
    """A correction that would be dropped for a new clash goes back to its author before baking."""
    from . import part_views

    row = state["members"][cid]
    peers = _interface_peers(state, row)
    if not peers:
        return
    part_views.previous_report(row)
    for peer, part in peers.items():
        if "sha256" in part:  # Earlier worker inputs only stored paths.
            part_views.checked_mesh(peer, part)
    scoped = {**state, "members": {cid: row}, "corrections": {}}

    def probe(part):
        evidence = {}
        report = dry_run_module_contacts(scoped, {cid: part}, sibling_built=peers, evidence=evidence)
        if (evidence.get("status") != "ready" or set(report["checkedSiblings"]) != set(peers)
                or any(pair["state"] == "uncertain" for pair in evidence["pairs"])):
            raise Problem(422, tr("部件 {id} 的装配检查未完成，请重试", id=cid), code="WORKFLOW_FIT_INCOMPLETE")
        return report, evidence

    procs.check_stop()
    shells = module_lods.detail_shells(recipe)
    with tempfile.TemporaryDirectory(prefix="as_revised_fit_") as tmp:
        candidate = Path(tmp) / "candidate.glb"
        candidate.write_bytes(export_glb(shells, recipe["palette"], stage="shape"))
        report, evidence = probe({"glbPath": str(candidate)})
    if report["ok"]:
        return
    prior, _ = probe(row["previous"])
    if not prior["ok"]:
        # A dependency may itself have been remade. Do not attribute a pre-existing issue to this revision.
        return
    raise ValueError(
        f"{cid}: the previous geometry fits these fixed dependencies. This edit would be rejected by assembly. "
        "Revise the patch against the previous operations. boundsM are the min/max XYZ of the placed meshes, "
        "Y up, in metres. They are not solid occupancy. The conflict uses the actual triangles. "
        "penetrationPct is the overlapping volume as a percentage of the smaller volume. "
        "points are nearest surface witnesses and anchor is the centre of the intersection bounding box, "
        "which can lie between disjoint contact regions. "
        + compact({"conflicts": report["conflicts"], **evidence})
    )


def dry_run_module_contacts(
    state: dict[str, Any],
    drafts: dict[str, Any],
    *,
    sibling_built: dict[str, Any] | None = None,
    max_penetration_pct: float = 8.0,
    contact_tol_m: float | None = None,
    evidence: dict | None = None,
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
                component_assembly.assemble_components(items, probe_glb)
                scene_owners: list[str] = []
                scene = load_scene(probe_glb, owners=scene_owners, geometry_only=True)[0]
                with mesh_clearance.inspection():
                    clearance = mesh_clearance.measure(scene, scene_owners)
            if evidence is not None:
                bounds = {}
                for (prim, _), name in zip(scene, scene_owners, strict=True):
                    points = prim.points[prim.indices.ravel()]
                    lo, hi = points.min(0), points.max(0)
                    if name in bounds:
                        lo, hi = np.minimum(lo, bounds[name][0]), np.maximum(hi, bounds[name][1])
                    bounds[name] = (lo, hi)
                evidence.update(status=clearance["status"], pairs=clearance.get("pairs", []),
                                boundsM={key: np.asarray(value, float).round(8).tolist() for key, value in bounds.items()},
                                maxPenetrationPct=max_penetration_pct, mountToleranceM=tol)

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


def with_contacts(report, conflicts, checked):
    """Add the findings for this geometry to the checks of its current surface."""
    checks = {**report, "dryRunContacts": {"ok": not conflicts, "conflicts": conflicts, "checkedSiblings": checked}}
    if conflicts:
        issues = list(checks.get("issues") or [])
        faults = list(checks.get("faults") or [])
        for c in conflicts:
            msg = (
                f"dry-run {c['kind']} with {c['peer']}"
                + (f" ({c['penetrationPct']}%)" if "penetrationPct" in c else f" (gap={c['gapM']}m)" if "gapM" in c else "")
            )
            issues.append(msg)
            faults.append(surface.fault("dry_run_contacts", msg, "shape"))
        checks.update(issues=issues, faults=faults, ok=False, score=max(0, int(checks.get("score", 10)) - 3 * len(conflicts)))
    return checks


def module_check(state):
    from .plan import asset_type_of

    ctx = gates.context()
    directory = ctx.new_dir()
    drafts = dict(state["drafts"])
    asset_type = asset_type_of(state)
    for cid in _active(state):
        ctx.check_cancelled()
        report = _check_member(cid, drafts[cid], state["members"][cid], state["platform"], asset_type=asset_type)
        corrected = _repair_parting_lines(state, cid, drafts[cid], report) if not report["ok"] and not state.get("repaint") else None
        drafts[cid] = corrected or {**drafts[cid], "checks": report}
    dry_run = dry_run_module_contacts(state, drafts) if (state.get("siblingBuilt") or len(drafts) > 1) else None
    if dry_run is not None:
        by_member: dict[str, list[dict[str, Any]]] = {}
        for conflict in dry_run["conflicts"]:
            by_member.setdefault(conflict["member"], []).append(conflict)
        for cid in _active(state):
            checks = with_contacts(drafts[cid]["checks"], by_member.get(cid, []), dry_run["checkedSiblings"])
            drafts[cid] = {**drafts[cid], "checks": checks}
    previews = _previews(state, drafts, directory)
    if dry_run is not None:
        previews["dryRunContacts"] = dry_run
    return {"drafts": drafts, "previews": previews}


def _reviews(raw, lists):
    members = raw.get("members")
    if not isinstance(members, dict) or set(members) != set(lists):
        raise ValueError(f"inspect exactly these members: {list(lists)}")
    reviews = {}
    for cid, checks in lists.items():
        row = members[cid]
        if not isinstance(row, dict) or not isinstance(row.get("issues"), list):
            raise ValueError(f"{cid}: missing review or issues")  # noqa: TRY004 - `ai.ask` sends a ValueError back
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


def module_review(state):
    from . import assembly_review

    return assembly_review.queue(state)


def route_module_review(state):
    return "module_shape" if state.get("corrections") else "__end__"


def module_output(state):
    best = state.get("best") or {}
    views = state.get("previews") or {}
    preview = views["progressPath"] if "progressPath" in views else views.get("hero")
    patch = state.get("palettePatch") or {}
    return {
        "parts": best,
        "renders": {"iso_color": preview, "hero": views.get("hero")},
        "progress": {k: v for k, v in (state.get("previews") or {}).items()
                     if k in ("progressPath", "bound", "pending", "missing")},
        **({"palettePatch": patch} if patch else {}),
    }
