"""Plan and dispatch structure-level jobs while retaining per-node contracts."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ...ai import Repair
from ...solid_surfaces import validate_palette
from ..types import ChildSpec


MAX_MODULES = 8  # the most the model is asked for; a plan with more is taken as well
REQUEST = """You are the lead 3D modeller. Inspect concept.png. Plan the actual complete asset in world space.
Keep total complexity appropriate for the image. Use {few} to {capacity} balanced structural modules for a complex asset.
A module is a spatial or mechanical subsystem, built by ONE worker with the whole image. Group related fixed
details, recesses, trim, lights and brackets with their host. A member is a distinct placement prototype inside
one module. Separate members ONLY for placement, silhouette, repetition, contact, or a real independent motion.
The whole plan has at most {most} members, whatever the number of copies. When the asset needs more, join fixed
neighbours, the smallest first, name all that was joined in the details, give the member boxes that hold all of it,
and keep moving members apart as long as there is room.
Model every visible feature; assign the small ones as details, never as individual jobs. Use fewer modules for
a simple object. Make every member substantial. Keep coupled fixed and moving members in the same module.
The tool builds custom lofts, offset profiles, cutouts, recessed panels, curved sweeps, tapered solids,
facets, path arrays and seeded surface variation. "formType" of a member is {form_types}
{freeform}, return {"freeform":true} instead: such an asset is planned part by part.

Establish one scale, perspective, balanced proportions, shared materials and lighting-independent sRGB colours.
Y up in metres, centred on x=z=0, ground y=0, +Z front. Use a common grid for all mounts and boundaries.
Local dimensions precede yaw about Y. Ensure mating faces actually meet. Allow clearance along moving ranges.
Every functional moving member needs a joint relative to a parent member. A hinge/spin origin is on the
first copy's actual bearing in WORLD metres. Infer only necessary mechanisms; decorative fasteners stay fixed.
When copies of one moving prototype sit on different supports, keep that single prototype. Add
"parents":["base_a","base_b",...] inside its joint in placement order. Each value is a host
member ID or exact placement ID. The default "parent" is still the first host member ID.
Respect occlusion. Estimate each clearly visible copy's own [left,top,right,bottom] box in 0..1 image fractions.
Give the best representative copy first. Omit boxes for uncertain or hidden copies. Use the same member
for all copies with the same design, even when scaled or rotated. Plan one complete unit of each repeated
subassembly. List the repeated world placements on each of its members. Do not include multiple copies
in a prototype, crop or detail list. Identify the same physical unit first for every member. Use local
arrays inside a host for fixed repeats. Reuse geometry only when its shape and interfaces agree.
Balance worker effort by unique geometry and surface complexity. Respect observed orientations and
negative spaces. Check contact surfaces and motion clearance in world space.
Use degrees in local Y,X,Z order for yaw, pitch and roll. Zero means upright.
Reuse one prototype across varying inclinations. Locate the centre so its base remains attached.
Trace all visible contours, occlusions and voids. Allow for relative thickness and visible detail in each
placement's dimensions. Workers build inside those bounds. Specify joint ranges relative to the shown pose.
Choose colours and surface responses from the current brief and visual evidence only.

Return compact JSON, one independent record per prototype. Use short snake_case IDs, concise
human-readable names in the user's language. Put dimensions and interfaces in the form. Keep details as
short concrete phrases with location, shape and depth. Avoid restating coordinates or shared style in prose.
{ "title": "short name of the whole asset", "targetLength": longest world dimension in metres, "style": "surface treatment, proportions and detailing rules",
  "palette": {"finish_id":["rrggbb",roughness01,metallic01,surface,emission0to8,coverage01,variation0to2]},
  "groups": {"module_id":"label"},
  "layout": {
    "member_id":{"group":"module_id","label":"label","form":"form and contact description",
      "formType":"hard_surface or organic","details":["feature","feature"],"finish":"finish_id finish_id",
      "poses":[[x,y,z,width,height,depth,yaw,pitch,roll,left,top,right,bottom]],
      "mountOn":["member_id"],"embedIn":["member_id"],"thin":false,"inferred":["unseen side"],
      "joint":{"parent":"member_id","type":"hinge","axis":"X","origin":[x,y,z],"range":[min,max]}}
  }}
Each pose is a flat numeric row. Omit ONLY the final four numbers when visibility is uncertain.
Use one row per copy. Keep every member in layout. Omit absent options. Embed only where penetration is
intentional. A static member must specify mountOn for real supporting seams required for EVERY copy.
Do not declare incidental neighbours as mounts. Joint parents are automatic mounts. Give joint axes in
the prototype's LOCAL coordinates before yaw and mirroring. Every copy rotates around its own real axis.
Joint type hinge (range in degrees), slide (range in metres, omit origin), spin (omit range);
axis X,Y,Z; ranges include 0.
Each finish requires the first three values. Optional fields default to {}, 0, 1, 1 respectively.
Surface is an object. Omitted effects contribute nothing. Use only the controls needed for this reference.
- layers: up to 12 rows [op,u,v,tone,roughDelta,relief,warp?,metalDelta?]. op is noise, wave, ridge or cells.
  Integer u,v are signed periods per tile in [-128,128], not both zero. tone is a relative sRGB change
  (scalar or RGB triple). tone, deltas and relief are in [-1,1]. warp is in [0,2] cycles.
- seed: unsigned 32-bit integer. micro: [tone,roughnessVariation,relief] in [0,1] for fine octaves.
- edge and contact: [darkening01,roughDelta,metalDelta] on measured curvature and occlusion respectively.
- clearcoat: [amount01,roughness01]. transmission: [amount01,ior1to4], independent of area coverage.
  For positive transmission, optional volume: [attenuationRGBHex,attenuationDistanceM,thicknessM].
Do not put scene illumination, shadows, or highlights into the paint. No background, floor or cast shadow.
"""


def reference_outline(image):
    """Sparse image-space landmarks, only for one confidently separated subject."""
    import cv2
    import numpy as np

    from .blockout import concept_mask

    if min(image.size) < 64:
        return None
    mask, _ = concept_mask(image)
    if mask is None:
        return None
    contours, tree = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return None
    parents = tree[0, :, 3]
    area = np.array([cv2.contourArea(c) for c in contours])
    outer = np.flatnonzero(parents < 0)
    main = outer[area[outer].argmax()]
    if area[main] < max(128, 0.85 * area[outer].sum()):
        return None
    h, w = mask.shape
    span = max(cv2.boundingRect(contours[main])[2:])

    def landmarks(index, limit):
        for scale in (0.006, 0.009, 0.013, 0.017, 0.021, 0.025, 0.03, 0.038):
            poly = cv2.approxPolyDP(contours[index], span * scale, True)[:, 0]
            if len(poly) < 3:
                return []
            if len(poly) <= limit:
                return np.round((poly + 0.5) / [w, h], 3).tolist()
        return []

    rim = landmarks(main, 48)
    if not rim:
        return None
    holes = np.flatnonzero((parents == main) & (area >= 0.008 * area[main]))
    holes = sorted(holes, key=area.__getitem__, reverse=True)[:3]
    return {"rim": rim, "openings": [points for i in holes if (points := landmarks(i, 10))]}


def lead_request(capacity, most, prior=None, outline=None, organic=False):
    """`most`: the members of the whole plan. No module is without one, so there are not more modules either.
    `organic`: single organic members are planned as modules too, because no website can build them."""
    from .plan import FORM_TYPE_MEANING

    n = min(most, max(4, min(MAX_MODULES, int(capacity))))
    prompt = REQUEST.replace("{few}", str(min(4, n))).replace("{capacity}", str(n)).replace("{most}", str(most))
    prompt = prompt.replace("{form_types}", FORM_TYPE_MEANING).replace("{freeform}", "If " + (
        "the primary subject is organic" if organic else "any member of the asset is organic")
        + ", or the brief names the tool or website that is to build a part")
    if prior:
        prompt += (
            "\nIndependent perspective estimate from straight edges (weak evidence, axes may swap). "
            "Azimuth is modulo 90, choose quadrant from visible front. Use this pitch and lens to "
            "infer dimensions where consistent with the concept. " + compact(prior)
        )
    if outline:
        prompt += (
            "\nEstimated visible contour [x,y] in image fractions, origin top left. Cross-check against the "
            "image. Use tips and notches to locate individual copies and their tilt. Preserve the width of "
            "gaps and exposed top faces between raised edges. Describe depth steps, surface slopes and "
            "layer thickness in each host's local proportions. These are projection cues, never a profile "
            "to extrude. Do not echo the points. " + compact(outline)
        )
    return prompt


CHECK = """Audit the structural plan against concept.png for omissions. Check copy counts, silhouette, opposing
faces, motion pivots, contact and trim. The worker builds details WITH the host. Add missing details to that host.
Return {"details":{"member":["feature"]},"missing":{"module_id":[member_array,...]}}. Use {} for empty maps.
Only add new members for missing independent prototypes. Use existing modules, palette, member array and
placement syntax. Do not duplicate an existing member or placement.
There is room for {room} more members in the whole plan. What has no room goes into the details of its host.
"""


def grouped(raw):
    """Translate a flat lead inventory once, preserving the existing module and retry contracts."""
    if "layout" not in raw:
        return raw
    records, titles = raw["layout"], raw.get("groups", {})
    if not isinstance(records, dict) or not records or not isinstance(titles, dict):
        raise ValueError("layout and groups must be objects keyed by member and group IDs")
    if "modules" in raw or "parts" in raw:
        raise ValueError("use only one layout, without a second inventory")
    modules = {}
    options = {"mountOn", "embedIn", "inferred", "joint", "thin", "cropBox", "formType", "backend"}
    for pid, record in records.items():
        if not isinstance(record, dict) or not isinstance(record.get("group"), str):
            raise ValueError(f"{pid}: supply an object with a group ID")  # noqa: TRY004 - `ai.ask` sends a ValueError back
        unknown = record.keys() - options - {"group", "label", "form", "details", "finish", "poses"}
        if unknown:
            raise ValueError(f"{pid}: unrecognized member fields {sorted(unknown)}")
        gid = record["group"]
        group = modules.setdefault(gid, {"title": titles.get(gid, gid), "members": []})
        poses = record.get("poses")
        if isinstance(poses, list):
            poses = [_flat_pose(p) for p in poses]
        group["members"].append([
            pid, record.get("label"), record.get("form"), record.get("details"), record.get("finish"),
            poses, {k: value for k, value in record.items() if k in options},
        ])
    if titles.keys() - modules.keys():
        raise ValueError("every named group must contain at least one member")
    return {k: v for k, v in raw.items() if k not in {"groups", "layout"}} | {"modules": modules}


def _flat_pose(row):
    # A 9-column row in the original module API can include a boolean and a
    # rectangle. Only translate literal, unambiguous numeric rows in layout.
    if not isinstance(row, list) or not all(type(v) in (int, float) for v in row):
        return row
    if len(row) in (9, 13):
        return [*row[:6], row[6:9], *([row[9:]] if len(row) == 13 else [])]
    if len(row) == 11:
        return [*row[:7], row[7:]]
    return row


def _placement(v):
    if isinstance(v, dict):
        return v
    if not isinstance(v, list) or len(v) not in (6, 7, 8, 9):
        raise ValueError("expected [x,y,z,w,h,d,yaw,imageBox?]")
    extra = v[7:]
    out = {"centerYUp": v[:3], "sizeYUp": v[3:6], "rotationYDeg": v[6] if len(v) > 6 else 0}
    if isinstance(out["rotationYDeg"], list):
        angles = out["rotationYDeg"]
        if len(angles) != 3:
            raise ValueError("orientation must be [yaw,pitch,roll]")
        out.update(zip(("rotationYDeg", "rotationXDeg", "rotationZDeg"), angles, strict=True))
    for option in extra:
        if type(option) is bool:
            out["mirrorX"] = option
        elif option is not None:
            out["imageBox"] = option
    return out


def member(row, group_id, palette):
    if not isinstance(row, list) or len(row) not in (6, 7):
        raise ValueError("member needs id,label,form,details,finish ids,placements,options?")
    pid, label, description, details, finishes, placements = row[:6]
    opt = (row[6] or {}) if len(row) > 6 else {}
    if not isinstance(opt, dict) or not isinstance(placements, list):
        raise ValueError(f"{pid}: options must be an object and placements an array")  # noqa: TRY004 - `ai.ask` sends a ValueError back
    keys = finishes.split() if isinstance(finishes, str) else finishes
    if not isinstance(keys, list) or not keys or any(not isinstance(k, str) or k not in palette for k in keys):
        raise ValueError(f"{pid}: use only declared finish ids from {list(palette)}")
    return {
        "id": pid,
        "label": label,
        "assembly": group_id,
        "description": description,
        "details": details,
        "material": " ".join(keys),
        "placements": [_placement(v) for v in placements],
        **{k: opt[k] for k in ("embedIn", "mountOn", "thin", "inferred", "joint", "cropBox", "formType", "backend") if k in opt},
    }


def _sections(raw):
    groups = raw.get("modules")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("modules must be an object with one key for every module")
    palette = validate_palette(raw.get("palette"))
    sections = {}
    for gid, group in groups.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", gid) or not isinstance(group, dict):
            raise ValueError("use short snake_case module ids")
        rows = group.get("members")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{gid}: each module needs members")
        sections[gid] = rows
    return palette, sections


def member_count(raw):
    return sum(len(rows) for rows in _sections(raw)[1].values())


def expand(raw):
    palette, sections = _sections(raw)
    titles = {gid: str(raw["modules"][gid].get("title") or gid) for gid in sections}
    parts = [member(row, gid, palette) for gid, rows in sections.items() for row in rows]
    style = str(raw.get("style") or "")
    return {"title": raw.get("title"), "targetLength": raw.get("targetLength"), "parts": parts, "visibleKinds": len(parts), "notes": style}, {
        "palette": palette,
        "titles": titles,
        "style": style,
        "jointAxes": "local",
    }


def repair_rows(raw, verify, error):
    """Recover a small invalid subset without asking the lead to redraw the entire layout."""
    from copy import deepcopy

    from . import plan

    length = raw.get("targetLength")
    if type(length) not in (float, int) or not 0.001 <= length <= 10000:
        return None
    try:
        palette, sections = _sections(raw)
    except ValueError:
        return None
    index = {}
    for gid, rows in sections.items():
        for i, row in enumerate(rows):
            if (
                not isinstance(row, list)
                or not row
                or not isinstance(row[0], str)
                or not plan._ID.fullmatch(row[0])
            ):
                return None
            if row[0] in index:
                return None
            index[row[0]] = (gid, i)
    if len({pid.casefold() for pid in index}) != len(index):
        return None
    failed = {}
    for pid, (gid, i) in index.items():
        row = sections[gid][i]
        try:
            part = plan.normalise_part(member(row, gid, palette))
            plan._check_bounds([part], length)
            hosts = [*part["embedIn"], *part.get("mountOn", [])]
            if part.get("joint"):
                hosts.append(part["joint"]["parent"])
            if any(host not in index or host == pid for host in hosts):
                raise ValueError("host must be a different member ID from the inventory")
        except ValueError as exc:
            failed[pid] = {"module": gid, "member": row, "issue": str(exc)}
    if not failed or len(failed) > min(5, len(index) // 2):
        return None

    def restore(reply):
        changes = reply.get("replacements")
        if set(reply) != {"replacements"} or not isinstance(changes, dict) or changes.keys() != failed.keys():
            raise ValueError(f"provide replacements only for {list(failed)}")
        repaired = deepcopy(raw)
        for pid, row in changes.items():
            if not isinstance(row, list) or not row or row[0] != pid:
                raise ValueError(f"keep the original member ID {pid}")
            gid, i = index[pid]
            repaired["modules"][gid]["members"][i] = row
        # All global invariants (including joints and duplicate placement IDs)
        # still apply to the combined result. No unvalidated members are reused.
        return verify(repaired)

    prompt = (
        'Repair the listed planning rows only. Return {"replacements":{"member_id":member_array,...}}. '
        "Keep IDs, geometry, details, options and placements intact except where the reported issue "
        "requires a correction. A member is [id,label,form,[details],space-separated finish IDs,"
        '[[x,y,z,w,h,d,yawDeg,imageBox?],...],{"formType":"hard_surface" or "organic",...options}]. Y up, metres, ground Y=0. '
        "Use member IDs for mounts, embeds and joint parents. Do not repeat the full plan. "
        + compact({"targetLength": length, "finishIds": list(palette), "inventory": list(index), "repair": failed})
    )
    return Repair(str(error), prompt, restore)


def added_details(raw, parts):
    """What a second look adds to the parts that are there."""
    known = {p["id"] for p in parts}
    details = raw.get("details", {})
    if not isinstance(details, dict):
        raise ValueError("details must be an object")  # noqa: TRY004 - `ai.ask` sends a ValueError back
    for cid, items in details.items():
        if (
            cid not in known
            or not isinstance(items, list)
            or not all(isinstance(d, str) and d.strip() for d in items)
        ):
            raise ValueError("details must map an existing member to text features")
    return details


def detail_additions(raw, parts, plan):
    details = added_details(raw, parts)
    missing = raw.get("missing", {})
    if not isinstance(missing, dict):
        raise ValueError("missing must be an object")  # noqa: TRY004 - `ai.ask` sends a ValueError back
    rows = []
    for gid, additions in missing.items():
        if gid not in plan["titles"] or not isinstance(additions, list):
            raise ValueError("missing must map an existing module to member arrays")
        rows.extend(member(row, gid, plan["palette"]) for row in additions)
    return rows, details


def compact(structure) -> str:
    text = json.dumps(structure, ensure_ascii=False, separators=(",", ":"))
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:  # half of an emoji can only be sent as an escape
        return json.dumps(structure, separators=(",", ":"))
    return text


def inventory_coverage(parts, image):
    """Triage only the extra inventory pass. All geometry and review gates still run."""
    import cv2
    import numpy as np

    from .blockout import concept_mask

    boxes = [[p["imageBox"] for p in c["placements"] if p.get("imageBox")] for c in parts]
    count = sum(map(len, boxes))
    if (
        not parts
        or any(not group for group in boxes)
        or count < 0.7 * sum(len(c["placements"]) for c in parts)
        or any(not c.get("details") for c in parts)
        or sum(len(c["details"]) for c in parts) < 3 * len(parts)
    ):
        return None
    mask, _ = concept_mask(image)
    if mask is None:
        return None
    h, w = mask.shape
    covered = np.zeros_like(mask, dtype=bool)
    # A single frame-filling rectangle provides little evidence of coverage.
    # Require support from the smaller regional boxes too.
    regional = np.zeros_like(covered)
    for group in boxes:
        for l, t, r, b in group:
            x0, y0 = max(0, int(l * w)), max(0, int(t * h))
            x1, y1 = min(w, int(np.ceil(r * w))), min(h, int(np.ceil(b * h)))
            covered[y0:y1, x0:x1] = True
            if (r - l) * (b - t) < 0.24:
                regional[y0:y1, x0:x1] = True
    mask = mask.astype(bool)
    boundary = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not boundary.any():
        return None
    return {
        "area": float(covered[mask].mean()),
        "edges": float(covered[boundary].mean()),
        "regional": float(regional[mask].mean()),
    }


def inventory_complete(coverage):
    return bool(
        coverage and coverage["area"] >= 0.97 and coverage["edges"] >= 0.91 and coverage["regional"] >= 0.55
    )


def spatial_context(state):
    """Give each worker read-only context for every neighbour, at every placement."""
    return {
        cid: {
            "module": c["assembly"],
            "instanceIds": [p["id"] for p in c["placements"]],
            "role": c.get("description", ""),
            "finishes": c.get("material", ""),
            "copies": [
                [
                    *p["centerYUp"],
                    *p["sizeYUp"],
                    [p.get(f"rotation{axis}Deg", 0) for axis in "YXZ"]
                    if p.get("rotationXDeg") or p.get("rotationZDeg")
                    else p.get("rotationYDeg", 0),
                    bool(p.get("mirrorX")),
                    p.get("imageBox"),
                ]
                for p in c["placements"]
            ],
            **({"joint": c["joint"]} if c.get("joint") else {}),
            **(
                {"parents": [p.get("jointParent", c["joint"]["parent"]) for p in c["placements"]]}
                if c.get("joint") and any(p.get("jointParent") for p in c["placements"])
                else {}
            ),
            **({"embedIn": c["embedIn"]} if c.get("embedIn") else {}),
            **({"mountOn": c["mountOn"]} if c.get("mountOn") else {}),
        }
        for cid, c in state["components"].items()
        if cid in state["order"]
    }


def _cost(row):
    """Estimate authoring effort, independent of the number of expanded meshes."""
    import math

    c = row["component"]
    copies = c["placements"]
    # A large repeated silhouette requires a more expressive prototype.
    # Array expansion itself is free, so bound the influence of instance count.
    areas = [max(0.0, p[2] - p[0]) * max(0.0, p[3] - p[1]) for copy in copies if (p := copy.get("imageBox"))]
    silhouette = math.sqrt(max(areas, default=0.0))
    estimate = 4 + len(c.get("details") or []) + 2 * bool(c.get("joint"))
    return estimate + min(8.0, math.log2(len(copies) + 1) * 2.25) + 9 * silhouette


def _balanced(groups, spec):
    """Keep logical modules intact where possible. Never separate a connected joint chain."""
    slots = spec["capacity"]  # agents that build side by side
    batches = [(key, spec["titles"][key], rows) for key, rows in groups.items()]

    def cost(batch):
        return sum(map(_cost, batch[2].values()))

    def rank(batch):
        return (-cost(batch), batch[0])

    # Group an oversized module only by independently mounted subassemblies.
    # No operation-level tasks, including for arrays with hundreds of copies.
    average = sum(map(cost, batches)) / max(1, min(slots, len(batches)))
    for batch in sorted(batches, key=rank):
        if len(batches) >= slots or len(batch[2]) < 4 or cost(batch) < average * 1.45:
            continue
        key, title, rows = batch
        units = [{cid} for cid in rows]
        for cid, row in rows.items():
            parent = (row["component"].get("joint") or {}).get("parent")
            if parent not in rows:
                continue
            connected = [u for u in units if cid in u or parent in u]
            units = [u for u in units if u not in connected] + [set.union(*connected)]
        if len(units) < 2:
            continue
        chunks = [set(), set()]
        costs = [0.0, 0.0]

        def unit_cost(unit, rows=rows):
            return sum(_cost(rows[cid]) for cid in rows if cid in unit)

        for unit in sorted(units, key=unit_cost, reverse=True):
            k = int(costs[1] < costs[0])
            chunks[k].update(unit)
            costs[k] += unit_cost(unit)
        if min(costs) < average * 0.38:
            continue
        batches.remove(batch)
        for i, chunk in enumerate(chunks):
            sub = {cid: row for cid, row in rows.items() if cid in chunk}
            batches.append((f"{key}.{i + 1}", f"{title} {i + 1}", sub))
    # If more modules were requested than workers, combine small
    # independent groups only when doing so improves the critical path.
    while len(batches) > max(4, slots):
        ordered = sorted(batches, key=rank)
        a, b = ordered[-2:]
        if cost(a) + cost(b) > cost(ordered[0]) * 1.12 or len(a[2]) + len(b[2]) > 5:
            break
        batches = ordered[:-2] + [(a[0] + "." + b[0], a[1] + " / " + b[1], {**a[2], **b[2]})]
    return sorted(batches, key=rank)


def _mount_frame(c, layout, sweeps):
    """Express the rest bearing on both modules in the worker's own units."""
    import numpy as np

    from ...assembly_constraints import corners, frame
    from .plan import representative

    pose = representative(c)
    center, rotation, half = frame(pose)
    scale = 50 / half
    if pose.get("mirrorX"):
        scale[0] *= -1

    def local(points):
        return (np.subtract(points, center) @ rotation) * scale

    data = {}
    for name, s in sweeps.items():
        if s["parent"] != pose["id"]:
            continue
        line = np.array(s["axis"]) @ rotation * scale
        unit = line / max(1e-9, np.linalg.norm(line))
        data.setdefault("bearingLocal", {})[name] = [local(s["origin"]).round(2).tolist(), unit.round(4).tolist()]
    parent = (sweeps.get(pose["id"]) or {}).get("parent")
    for cid, peer in layout.items():
        copies = peer["placements"]
        p = next((p for p in copies if p["id"] == parent), None)
        if p is None:
            if cid not in (c.get("mountOn") or []) or not copies:
                continue
            p = min(copies, key=lambda q: np.linalg.norm(np.subtract(q["centerYUp"], center)))
        box = local(corners(p))
        data.setdefault("hostBoundsLocal", {})[p["id"]] = [
            box.min(0).round(1).tolist(),
            box.max(0).round(1).tolist(),
        ]
    return data


def _preserved_face_evidence(state) -> dict:
    """Preserve blockout faceEvidence across rebuilds when the reference image digest is unchanged."""
    block = state.get("blockout") or {}
    evidence = block.get("faceEvidence")
    if not isinstance(evidence, dict) or not evidence:
        return {}
    if not state.get("rebuild"):
        return evidence
    recorded_sha = (
        block.get("faceEvidenceSha256")
        or block.get("conceptSha256")
        or (state.get("modulePlan") or {}).get("conceptSha256")
    )
    concept_path = state.get("conceptPath")
    if recorded_sha:
        if not concept_path or not Path(concept_path).is_file():
            return {}
        from ...store import file_digest

        if file_digest(Path(concept_path)) != recorded_sha:
            return {}
    return evidence


def group_children(state, members: list[ChildSpec]) -> list[ChildSpec]:
    """Schedule a module once. A local revision sends only the affected members."""
    spec = state["modulePlan"]
    groups: dict[str, dict] = {}
    for job in members:
        row = job["input"]
        gid = row["component"]["assembly"]
        if gid not in spec["titles"]:
            raise ValueError(f"undeclared module {gid}")
        groups.setdefault(gid, {})[job["key"]] = row
    context = spatial_context(state)
    from ...assembly_constraints import envelopes
    from .plan import asset_type_of, representative

    layout = {cid: state["components"][cid] for cid in context}
    sweeps = envelopes(layout, spec.get("jointAxes") == "local")
    for cid, c in layout.items():
        ids = {p["id"] for p in c["placements"]}
        nearby = {
            name: info["box"] for name, info in sweeps.items() if set(info["nearby"]) & ids or info["parent"] in ids
        }
        if nearby:
            context[cid]["clearanceBoxes"] = nearby
    evidence = _preserved_face_evidence(state)
    built = state.get("built") or {}
    asset_type = asset_type_of(state)

    def assigned(cid, row):
        data = {**row, **_mount_frame(layout[cid], layout, sweeps)}
        if evidence and (visible := evidence.get(representative(layout[cid])["id"])):
            data["faceEvidence"] = visible
        return data

    def siblings_for(group_keys):
        return {
            cid: {"glbPath": part["glbPath"]}
            for cid, part in built.items()
            if cid not in group_keys
            and cid in context
            and isinstance(part, dict)
            and part.get("glbPath")
            and Path(part["glbPath"]).is_file()
        }

    return [
        {
            "graph": "module",
            "key": gid,
            "title": title,
            "required": any(job["required"] for job in members if job["key"] in group),
            "input": {
                "moduleId": gid,
                "members": group,
                "layout": {
                    cid: assigned(cid, row) if cid in group else row
                    for cid, row in context.items()
                },
                "design": spec,
                "assetType": asset_type,
                "conceptPath": state["conceptPath"],
                "pictures": state.get("pictures") or [],
                "camera": state.get("camera") or {},
                "platform": state.get("platform") or "pc",
                "overlayPath": (state.get("blockout") or {}).get("overlayPath"),
                **(
                    {"siblingBuilt": sibs}
                    if (sibs := siblings_for(group.keys()))
                    else {}
                ),
                **(
                    {"assemblyComparison": state["renders"]["compare"]}
                    if state.get("rebuild") and (state.get("renders") or {}).get("compare")
                    else {}
                ),
                **({"circled": state["circled"]} if state.get("rebuild") and state.get("circled") else {}),
            },
        }
        for gid, title, group in _balanced(groups, spec)
    ]


def member_results(jobs, results):
    """A failed worker cannot override unrelated members or publish a partial success."""
    expected = {j["key"]: list(j["input"]["members"]) for j in jobs if j["graph"] == "module"}
    for result in results:
        key = result["key"]
        if key not in expected:
            yield result
            continue
        raw_out = result.get("output") or {}
        output = raw_out.get("parts") or {}
        palette_patch = raw_out.get("palettePatch")
        for idx, cid in enumerate(expected[key]):
            entry = {**result, "key": cid, "output": output.get(cid) or {}}
            if idx == 0 and isinstance(palette_patch, dict) and palette_patch:
                entry["palettePatch"] = palette_patch
            yield entry
