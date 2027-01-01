"""Plan and dispatch structure-level jobs while retaining per-node contracts."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ...ai import Repair
from ...solid_surfaces import validate_palette, validate_palette_keys
from ...surface_program import LAYER_FORMAT, TILE_SAMPLES, VECTOR_FORMAT, vector_errors
from ..types import ChildSpec
from .state import DRAWING_CHOICE


MASTER_TILE_SIZE = 512
MASTER_DENSITY = 1024
TILE_SCALE = (
    f"A new high-poly member repeats its {MASTER_TILE_SIZE} px tile over "
    f"{1000 * MASTER_TILE_SIZE / MASTER_DENSITY:g} mm of local UV distance. Divide that distance by "
    "the absolute nonzero u or v for the nominal period along that axis. A face larger than the tile shows the same tile again "
    "and again, so a light, dark or raised spot in it comes back at that distance. "
    f"The {TILE_SAMPLES} px source fields are refined to the output tile with micro detail."
)


REQUEST = """Return only the JSON inventory of the subject of concept.png. Background, ground and shadows are excluded.
One member can contain the whole asset with multiple materials and editable features. Distinct members support
independent placement, motion, reuse or replacement. Up to {capacity} workers can work at once. There are at most {most} members
because each needs its own drawing, build, inspection and textures. Copies share one design.
The worker sees the brief, concept and shared design. It determines local construction. "form" gives shape and
interfaces. "details" lists landmarks requiring individual visible evidence in both drawing and finished model,
[] when none. The program constructs a blockout from poses, measures the camera and checks the assembly.
The worker supports lofts, profiles, cutouts, recesses, sweeps, tapers, facets, path and surface arrays, variation
and repeats. formType: {form_types}
{freeform}, return {"freeform":true} for part-by-part planning instead.

IDs are snake_case, labels in the user's language. Omit unused options. Declare shared facts once:
{"title":"name","targetLength":longest_world_dimension_metres,"style":"shared design",
 "palette":{"finish_id":["rrggbb",roughness01,metallic01,surface,emission,opacity01,variation]},
 "layout":{"member_id":{
 "label":"name","form":"shape and contacts","formType":"hard_surface or organic",
 "details":["observable requirement"],"drawingMethod":"picture or projection","finish":"space-separated finish IDs",
 "poses":[[x,y,z,width,height,depth,yaw,pitch,roll,left,top,right,bottom]]}}}
World metres, Y up, +Z front, ground y=0, centred on x=z=0. Each copy has one numeric pose row:
centre, full local envelope including protrusions, intrinsic Y/X/Z degrees, then optional first-copy box
in 0..1 image fractions for measurement (omit its four numbers if uncertain). The program measures inventory
coverage from these boxes. Missing or insufficient coverage requires another visual inventory pass. Use the same first unit for
related repeated members. A row ending after depth has zero rotation. Workers fit geometry to the envelope.
Shared interface dimensions belong in form.

Optional member fields:
- group: explicit module ID for related members. Its label can be set in top-level groups:{module_id:label}.
  A member without group is independent, with its own ID and label. jointDesign requires an explicit group.
- dependsOn: acyclic list of members whose verified geometry is needed as input. Mounts alone do not delay work.
  Workers are independent. jointDesign:true requests joint work with marked group members with the same prerequisites.
- mountOn: member IDs every copy contacts. embedIn: IDs allowed to intersect. Other penetration is reported.
- joint: {parent:hostMemberId,type:hinge|slide|spin,axis:X|Y|Z,origin:[x,y,z],range:[min,max],asked:boolean}.
  Parent is a mount. For different supports, add parents:[member or placement ID per copy] in pose order.
  Axis is local before rotation/mirroring. Origin is first copy's world bearing in metres (omit for slide).
  Range includes zero, in degrees or slide metres (omit for spin). asked is true when the request states the range. Motion is checked for
  collisions: a range that was not asked for is reduced to its free part, one that was asked for stays and is reported.
- thin: boolean. inferred: list of features unseen in the reference.

"""

PALETTE_GUIDE = """Palette: first three values required, colour is surface sRGB before lighting. Optional values default to
{},0,1,1 respectively. Emission multiplies colour into light, opacity controls coverage, variation scales layers
and micro. surface={} is uniform. Optional surface fields:
- """ + LAYER_FORMAT + " " + TILE_SCALE + """
- """ + VECTOR_FORMAT + """
- seed: uint32. micro changes sub-tile noise down to one texel. Unit strength changes colour by ~20%,
  roughness by ~0.1 and slope by ~3 degrees. Positive transmission enables
  volume:[attenuationRGBHex,attenuationDistanceM,thicknessM] independently of opacity.
"""


SURFACES_LINE = ' "palette":{"finish_id":["rrggbb",roughness01,metallic01,surface,emission,opacity01,variation]},\n'
SURFACES_ONLY = (' "surfaces":{"finish_id":{"substance":"...","finish":"...","tone":"..."}},\n', """
Surfaces: the three texts name the material, its surface treatment and its colour in the user's language. A finish ID is a
temporary mark of this plan. An independent session designs the appearance from the same concept and brief at the same time. Its
samples are assigned to these IDs afterwards, using the three texts and the members that carry them. Areas that differ in
appearance need different IDs. Colour values and surface parameters are not part of this answer.
""")


def finish_ids(design):
    """The surface marks of a plan, also while their appearance is still being designed elsewhere."""
    return list(design["surfaces"] if "surfaces" in design else design["palette"])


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


def lead_request(capacity, most, prior=None, outline=None, organic=False, surfaces=False):
    """`capacity`: the jobs that run at the same time. `most`: the members of the whole plan.
    `organic`: single organic members are planned as modules too, because no website can build them.
    `surfaces`: the plan only names its surfaces, their appearance comes from the independent concept study."""
    from .plan import FORM_TYPE_MEANING

    line, guide = SURFACES_ONLY if surfaces else (SURFACES_LINE, PALETTE_GUIDE)
    prompt = (REQUEST.replace(SURFACES_LINE, line) + guide).replace("{capacity}", str(int(capacity))).replace("{most}", str(most))
    prompt = prompt.replace("{form_types}", FORM_TYPE_MEANING).replace("{freeform}", "If " + (
        "the primary subject is organic" if organic else "any member of the asset is organic")
        + ", or the brief names the tool or website that is to build a part")
    if prior:
        prompt += (
            "\nThe perspective of the image, estimated from its straight edges. The estimate is weak: axes may be swapped, "
            "and azimuth is known modulo 90, so which side is the front is seen only in the image. " + compact(prior)
        )
    if outline:
        prompt += (
            "\nThe visible contour [x,y] of the asset in image fractions, origin top left, measured in the picture and coarse: its "
            "tips and notches show where copies stand and how they lean. It is a projection and says nothing about depth. "
            + compact(outline)
        )
    from ...assembly_alignment import GUIDE
    return prompt + GUIDE + "\nEach member needs drawingMethod. " + DRAWING_CHOICE + "\n"


CHECK = """This is the plan of the model of concept.png. The model gets what is in the plan and nothing else. Find what the
image shows and the plan does not have. A detail is built by the worker of the member it is added to, as part of it; a new member
is for a piece that is placed, repeated or moved on its own. The plan is kept as it is, and what you return is added to it:
{"details":{"member":["feature"]},"missing":{"module_id":[member_array,...]}}. Use {} for empty maps.
New members go into the existing modules, with the finishes of the palette and the member array and placement syntax below.
There is room for {room} more members in the whole plan. What has no room goes into the details of a member.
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
    independent = {pid for pid, record in records.items() if isinstance(record, dict) and "group" not in record}
    if independent & titles.keys():
        raise ValueError("a named group requires an explicit group on its members")
    options = {"mountOn", "embedIn", "fitting", "inferred", "joint", "thin", "cropBox", "formType", "backend",
               "dependsOn", "drawingMethod", "jointDesign"}
    for pid, record in records.items():
        if not isinstance(record, dict) or ("group" in record and not isinstance(record["group"], str)):
            raise ValueError(f"{pid}: supply an object with an optional group ID")  # noqa: TRY004
        if record.get("group") in independent or (pid in independent and record.get("jointDesign")):
            raise ValueError(f"{pid}: a shared group needs explicit group IDs distinct from independent members")
        unknown = record.keys() - options - {"group", "label", "form", "details", "finish", "poses"}
        if unknown:
            raise ValueError(f"{pid}: unrecognized member fields {sorted(unknown)}")
        gid = pid if pid in independent else record["group"]
        title = record.get("label") if pid in independent else titles.get(gid, gid)
        group = modules.setdefault(gid, {"title": title, "members": []})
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
        **{k: opt[k] for k in ("embedIn", "mountOn", "fitting", "thin", "inferred", "joint", "cropBox", "formType", "backend",
                              "dependsOn", "drawingMethod", "jointDesign") if k in opt},
    }


def _sections(raw):
    groups = raw.get("modules")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("modules must be an object with one key for every module")
    sections = {}
    for gid, group in groups.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", gid) or not isinstance(group, dict):
            raise ValueError("use short snake_case module ids")
        rows = group.get("members")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{gid}: each module needs members")
        sections[gid] = rows
    return sections


def member_count(raw):
    return sum(len(rows) for rows in _sections(raw).values())


def _appearance(raw):
    """Either complete values, or names whose values the concept study supplies."""
    if "surfaces" not in raw:
        return {"palette": validate_palette(raw.get("palette"))}
    from ... import material_tiles

    validate_palette_keys(raw["surfaces"])
    return {"surfaces": {key: material_tiles.designation(words) for key, words in raw["surfaces"].items()}}


def expand(raw):
    sections = _sections(raw)
    appearance = _appearance(raw)
    palette, = appearance.values()
    titles = {gid: str(raw["modules"][gid].get("title") or gid) for gid in sections}
    parts = [member(row, gid, palette) for gid, rows in sections.items() for row in rows]
    style = str(raw.get("style") or "")
    return {"title": raw.get("title"), "targetLength": raw.get("targetLength"), "parts": parts, "visibleKinds": len(parts), "notes": style}, {
        **appearance,
        "titles": titles,
        "style": style,
        "jointAxes": "local",
    }


def _repair_palette(raw, verify, error):
    """The layout and all unaffected finishes stay fixed. Revalidate the entire combined plan."""
    palette = raw["palette"]
    failed = {}
    for key, entry in palette.items():
        try:
            validate_palette({key: entry})
        except ValueError as exc:
            failed[key] = {"entry": entry, "issue": str(exc)}
    if not failed:
        return None

    vectors = {}
    for key in failed:
        entry = palette[key]
        if not (isinstance(entry, list) and len(entry) > 3 and isinstance(entry[3], dict)):
            break
        fields = vector_errors(entry[3])
        if not fields:
            break
        vectors[key] = {field: {"value": entry[3][field], "issue": reason} for field, reason in fields.items()}
    if vectors.keys() == failed.keys():
        def restore_vectors(reply):
            edits = reply.get("vectors") if isinstance(reply, dict) else None
            if (not isinstance(edits, dict) or set(reply) != {"vectors"} or edits.keys() != vectors.keys()
                    or any(not isinstance(edits[k], dict) or edits[k].keys() != fields.keys()
                           for k, fields in vectors.items())):
                raise ValueError("Return only the requested vectors with the same finish IDs and field names.")
            result = dict(palette)
            for key, changes in edits.items():
                entry = list(palette[key])
                entry[3] = {**entry[3], **changes}
                result[key] = entry
            return verify({**raw, "palette": result})

        return Repair(str(error), 'Correct only these arrays. Other parameters and layout are retained. '
                      'Return {"vectors":{"finish_id":{"field":[numbers]}}}. '
                      + VECTOR_FORMAT + "\n" + compact(vectors), restore_vectors)

    def restore(reply):
        edits = reply.get("palette") if isinstance(reply, dict) else None
        if not isinstance(edits, dict) or set(reply) != {"palette"} or edits.keys() != failed.keys():
            raise ValueError(f"Return only the corrected palette entries for {list(failed)}")
        return verify({**raw, "palette": {**palette, **edits}})

    return Repair(str(error), 'Correct only the reported palette entries, retaining IDs and other values. '
                  'Return {"palette":{"finish_id":[sRGB,roughness01,metallic01,surface?,emission?,opacity01?,'
                  'variation?,flags?]}}. The original layout and other finishes are retained. '
                  + VECTOR_FORMAT + " " + LAYER_FORMAT + "\n" + compact(failed), restore)


def repair_rows(raw, verify, error):
    """Recover invalid entries without asking the lead to redraw the entire layout."""
    from copy import deepcopy

    from . import plan

    length = raw.get("targetLength")
    if type(length) not in (float, int) or not 0.001 <= length <= 10000:
        return None
    try:
        sections = _sections(raw)
        validate_palette_keys(raw["surfaces"] if "surfaces" in raw else raw.get("palette"))
    except ValueError:
        return None
    try:
        palette, = _appearance(raw).values()
    except ValueError:
        return None if "surfaces" in raw else _repair_palette(raw, verify, error)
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
    if not failed:
        return None

    def restore(reply):
        changes = reply.get("replacements") if isinstance(reply, dict) else None
        if not isinstance(changes, dict) or set(reply) != {"replacements"} or changes.keys() != failed.keys():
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
        '[[x,y,z,w,h,d,yawDeg,imageBox?],...],{"formType":"hard_surface" or "organic","drawingMethod":method,...options}]. Y up, metres, ground Y=0. '
        "Use member IDs for mounts, embeds and joint parents. Do not repeat the full plan. "
        + DRAWING_CHOICE + "\n" + compact({"targetLength": length, "finishIds": list(palette), "inventory": list(index), "repair": failed})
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
        rows.extend(member(row, gid, finish_ids(plan)) for row in additions)
    return rows, details


def compact(structure) -> str:
    text = json.dumps(structure, ensure_ascii=False, separators=(",", ":"))
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:  # half of an emoji can only be sent as an escape
        return json.dumps(structure, separators=(",", ":"))
    return text


def inventory_coverage(parts, image, *, measurement=None):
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
    ):
        return None
    mask, _ = concept_mask(image, measurement=measurement)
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
    coverage = {
        "area": float(covered[mask].mean()),
        "edges": float(covered[boundary].mean()),
        "regional": float(regional[mask].mean()),
    }
    if len(parts) == 1 and len(parts[0]["placements"]) == 1:
        # A single object has no regional siblings. Compare its declared extent with
        # the measured silhouette bounds, so a loose full-frame box is not evidence.
        ys, xs = np.where(mask)
        bounds = np.zeros_like(covered)
        bounds[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
        coverage["extent"] = float((covered & bounds).sum() / (covered | bounds).sum())
    return coverage


def inventory_complete(coverage):
    return bool(
        coverage and coverage["area"] >= 0.97 and coverage["edges"] >= 0.91
        and (coverage["extent"] >= 0.91 if "extent" in coverage else coverage["regional"] >= 0.55)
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
            **({"fitting": c["fitting"]} if c.get("fitting") else {}),
        }
        for cid, c in state["components"].items()
        if cid in state["order"]
    }


def _assignments(groups, spec):
    """The lead chose the task boundaries. The execution pool limits concurrency without rewriting them."""
    return [(key, spec["titles"][key], rows) for key, rows in groups.items()]


def task_layout(layout, members, active):
    """Only the declared interfaces of this job. Resolve joint anchors by explicit placement IDs."""
    wanted = set(active)
    anchors = set()
    for cid in active:
        component = members[cid]["component"]
        for key in ("embedIn", "mountOn", "dependsOn"):
            wanted.update(component.get(key) or [])
        for rule in (component.get("fitting") or {}).values():
            anchors.update(m["target"] for m in rule["mates"])
        if component.get("joint"):
            anchors.add(component["joint"]["parent"])
            anchors.update(p["jointParent"] for p in component["placements"] if p.get("jointParent"))
    return {cid: row for cid, row in layout.items()
            if cid in wanted or cid in anchors or anchors.intersection(row.get("instanceIds") or [])}


def _repair_assignments(state, assignments):
    """A returned component has its own mesh, edit request and evidence. Keep unfinished designs together."""
    queue = state.get("workQueue") or {}
    if (state.get("independentWorkers") and state.get("reviewRevisions")
            and not state.get("context") and not state.get("repaint")):
        split = []
        for key, title, members in assignments:
            joint = {}
            for cid, row in members.items():
                if len(members) == 1 or row["component"].get("jointDesign"):
                    joint[cid] = row
                else:
                    split.append((f"repair.{cid}", row["component"].get("label") or cid, {cid: row}))
            if joint:
                split.append((key, title, joint))
        return split
    if not queue or not state.get("reviewRevisions") or state.get("context") or state.get("repaint"):
        return assignments
    from . import part_views

    result = []
    for key, title, members in assignments:
        remaining = {}
        for cid, row in members.items():
            entry = queue.get(cid) or {}
            prior = row.get("previous") or {}
            report = prior.get("viewReview") or {}
            faults = report.get("faults")
            if (len(members) == 1 or row.get("start") != "shape" or not faults or not entry.get("fromComparison")
                    or report.get("passed") is not False or entry.get("request") != row.get("request")
                    or not any(item["fix"] == "shape" for item in faults)
                    or entry != part_views._correction(state, cid, report, faults)):
                remaining[cid] = row
                continue
            # Component and module IDs exclude dots. Keep task identities stable during interrupt replay.
            result.append((f"repair.{cid}", row["component"].get("label") or cid, {cid: row}))
        if remaining:
            result.append((key, title, remaining))
    return result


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
    from . import shared_finishes

    spec = state["modulePlan"]
    proposals = state.get("assemblyPatches") or {}
    groups: dict[str, dict] = {}
    for job in members:
        row = job["input"]
        access = (state.get("repairFinishes") or {}).get(job["key"])
        returned = (state.get("workQueue") or {}).get(job["key"], {})
        review = (row.get("previous") or {}).get("viewReview") or {}
        if row.get("finishTransfer"):
            # This member only consumes the assembly's explicit palette
            # decision. It cannot publish new values or block peer reviews.
            access = "fixed"
        elif (returned.get("fromComparison") and returned["fromComparison"] == review.get("comparisonSha256")
                and returned.get("request") == row.get("request") and review.get("passed") is False):
            kinds = {item["fix"] for item in review.get("faults", ())}
            requested = (state.get("viewRequests") or {}).get(job["key"])
            if not requested and kinds == {"shape"}:
                access = "fixed"
            elif ("mat" in kinds and review.get("finishScope") != "shared"
                    and (not requested or (row.get("assemblyRevision") and kinds == {"mat"}
                                            and row.get("start") == "mat"))):
                # A follow-up board can return just one of the newly
                # repainted surfaces. A prior request to edit this member
                # does not authorize changing every approved co-owner.
                access = "local"
        if access:
            row = {**row, "finishAccess": access}
        if job["key"] in proposals:
            # Only this member sees its own edit. The history and unrelated proposals
            # are never included in the child state or a later design conversation.
            row = {**row, "assemblyPatch": proposals[job["key"]]}
        elif row.get("assemblyRevision") and (state.get("workQueue") or {}).get(job["key"], {}).get("fromComparison"):
            request = state["workQueue"][job["key"]]
            report = (row.get("previous") or {}).get("viewReview") or {}
            if (request["fromComparison"] == report.get("comparisonSha256")
                    and request.get("stage") == row.get("start") and request.get("request") == row.get("request")
                    and (report.get("shapePatch") or report.get("palettePatch"))):
                # A camera correction can follow an assembly round. Keep the round for
                # attempt accounting and distinguish the new instruction by its proof.
                row = {**row, "fromComparison": request["fromComparison"]}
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

    # A worker can inspect stable siblings. A shape being replaced in the
    # same dispatch is not the surface it will actually be assembled with.
    changing = {job["key"] for job in members if job["input"].get("start") == "shape"}

    def siblings_for(group):
        available = context
        if state.get("workQueue") and state.get("reviewRevisions"):
            # Parallel repairs cannot attest to one another's unfinished geometry.
            # The parent tests the complete set again after the local workers finish.
            available = task_layout(context, group, group).keys() - state["workQueue"].keys()
        elif state.get("reviewRevisions") and state.get("rebuild") and changing:
            available = context.keys() - changing
        return {
            cid: {"glbPath": part["glbPath"], **({"sha256": part["sha256"]} if part.get("sha256") else {})}
            for cid, part in built.items()
            if cid not in group
            and cid in available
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
                **({"finishLocks": state["finishLocks"]} if state.get("finishLocks") else {}),
                **({"repaint": state["repaint"]} if state.get("rebuild") and state.get("repaint") else {}),
                "assetType": asset_type,
                "conceptPath": state["conceptPath"],
                **{k: state[k] for k in ("conceptSource", "measurement") if state.get(k)},
                **({"prompt": state["prompt"]} if state.get("prompt") and state.get("inputKind") != "edit" else {}),
                "pictures": state.get("pictures") or [],
                "camera": state.get("camera") or {},
                "platform": state.get("platform") or "pc",
                "overlayPath": (state.get("blockout") or {}).get("overlayPath"),
                **(
                    {"siblingBuilt": sibs}
                    if (sibs := siblings_for(group))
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
        for gid, title, group in shared_finishes.coordinate(state, _repair_assignments(state, _assignments(groups, spec)))
    ]


def member_results(jobs, results):
    """A failed worker cannot override unrelated members or publish a partial success."""
    from . import inspection

    expected = {j["key"]: j["input"] for j in jobs if j["graph"] == "module"}
    for result in results:
        key = result["key"]
        if key not in expected:
            yield result
            continue
        raw_out = result.get("output") or {}
        output = raw_out.get("parts") or {}
        palette_patch = raw_out.get("palettePatch")
        spec = expected[key]
        for cid in spec["members"]:
            entry = {**result, "key": cid, "output": output.get(cid) or {}}
            # A later retry can change a shared finish on just one draft.
            # A sibling must not publish that value if the draft is rejected.
            if result["status"] == "completed" and palette_patch:
                recipe, used = inspection.finish_recipe(cid, entry["output"])
                initial = validate_palette(spec["design"]["palette"])
                values = validate_palette(recipe["palette"])
                bound = {k: values[k] for k in palette_patch if k in used and values[k] != initial.get(k)}
                if bound:
                    if spec["members"][cid].get("finishAccess") == "fixed":
                        raise ValueError(f"{cid}: a geometry-only revision cannot change approved finish values")
                    entry["palettePatch"] = bound
            yield entry
