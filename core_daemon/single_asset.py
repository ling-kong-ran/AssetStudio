"""One concept, a measured turnaround, revisioned Blender geometry and game delivery."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from . import concept_guide, picture_request, shared_files
from .i18n import tr
from .local_reconstruction import local_file
from .store import Problem, file_digest

# Seconds are soft targets for an interactive agent. Count limits are enforced:
# (time target, turnaround drawings, previews, triangles).
MODES = {
    "quick": (300, 1, 4, 24000),
    "balanced": (600, 2, 8, 80000),
    "premium": (1200, 3, 14, 140000),
}
FORMS = Path(__file__).with_name("scripts") / "studio_forms.py"
JOINTS_GUIDE = """
Moving parts: give each one its own Part with the pivot on the line it turns about, and declare how it moves in
asset_preview params.joints, in your script's metres and axes. Angles are degrees, right-hand rule about axis.
  joints={"Lid": {"type": "hinge", "axis": "X", "range": [-100, 0]},  # hinged at the rear, it opens negative
          "Wheel": {"type": "spin", "axis": "X"},
          "Drawer": {"type": "slide", "axis": "Y", "range": [-.3, 0]},   # metres, pulls out to the front (-Y)
          "Latch": {"type": "fixed", "parent": "Lid"}}                   # moves with the lid
origin=[x,y,z] puts the axis elsewhere than the pivot. A part follows its parent. The modelled pose is 0.
check.joints sweeps each joint through its range: hits names what it strikes and from which value, range is
the part that is clear, posesPath shows each joint at the end of its range. asset_deliver refuses joints that
collide, and an articulated job needs at least one moving joint. To change only the joints, call
asset_preview with params.joints alone: the same model is checked again without a build or a preview.
"""
START = (
    concept_guide.WORKFLOW_ADVICE
    + " Concept image rules: assetstudio://concept-guide.\n"
    + """Step 1, complete a 4-view orthographic turnaround sheet (front, side, back, top) — fill only what is missing:
- 1 concept image: call model_3d(action="asset_views", job_id=..., params={"generate":true}) or draw all 4 views with your own image tool from turnaround.prompt with conceptPath attached and pass params.sheet_path.
- 3-view sheet: preserve the 3 existing views, draw only the missing 4th view matching them, and pass all 4 via params.images={front,side,back,top} (or a completed sheet_path).
- Invalid/inconsistent 4-view sheet: regenerate a clean, consistent 4-view sheet via asset_views or your image tool.
Pass params.size (longest dimension in metres) when you know the real size. Then follow the returned nextHint.
Nothing is modelled without the drawings. If AssetStudio has no image channel and you have no image tool, stop and tell
the user to set up an image channel in AI Channels or to give you four drawings of their own. The job stays at this step:
once either exists, call asset_views again with the same job_id.
"""
)

GUIDE = """You model from four registered orthographic drawings of the concept, then the standard material process
generates layered PBR textures directly on your mesh. Read turnaround.rulersPath first: every view sits on a metric
grid in ONE frame. Metres, X right, Y rear,
Z up, ground at Z=0. front and back show (x,z). side shows (y,z) with the object's front at the left. top shows (x,y)
with the front at the bottom. The drawings are an image model's reading of the concept: where they contradict
conceptPath, the concept wins. turnaround.consistency.trusted names the views that are modelling targets. A back or
top drawing whose proportions or outline contradict front and side is left out, with the contradicting region in
conflicts. A side drawing that faced the other way from the top drawing is mirrored for you and listed in repairs:
check on the rulers that the end the concept shows as the front is at the left of the side view and the bottom of the
top view, and if it is at the other end in both, call asset_views(job_id, params={"swap_front_rear":true}).
If the sheet shows the wrong object, a broken layout, or a view that misreads the design, call asset_views again:
with params.notes saying what to correct, or with a sheet
from your own image tool. That also works after a preview, when the check shows two drawings placing a part
differently. Revisions built from replaced drawings cannot be delivered, so preview again afterwards.

Plan parts by function: the fixed body, each part a game would move, swap or animate. 2 to 8 parts is typical.
Read every coordinate off the rulers. Never guess a depth that the side or top view shows.

Write a Blender Python script, then call
asset_preview(job_id, params={script_path, inventory:{PartName:"what it is; what is inferred"}, materials:{...}}).

from studio_forms import Part, mat, finish, X, Y, Z, VIEWS
paint = mat(slot_name, srgb_hex, metal=metallic, rough=roughness, glow=emission, transmission=amount, ior=ior)
body = Part(part_id, pivot=pivot_xyz)     # unique ASCII name, pivot in world metres

Shapes measured from the drawings. Prefer these: they follow the drawn outline exactly.
  body.form(paint, Z, front=(x0,z0,x1,z1), side=(y0,z0,y1,z1), power=2, steps=40, n=32)
    Solid whose sections along an axis are sized by two views that both show that axis.
    Z uses front (or back) + side. X uses front + top. Y uses side + top. A box (u0,v0,u1,v1) selects the region
    of a drawing in its own axes, True takes the whole drawing. power 2 is elliptical, 4 a rounded box, 10 a box.
    With a single view the section is round. Rows with several runs are bridged, so box each limb separately.
  body.trace(paint, "side", depth=(x0,x1), box=(y0,z0,y1,z1), color=None, tol=60, round=0, edge=None)
    The outline of a region, holes included, between two coordinates along the view direction (front and back
    along y, side along x, top along z). color="rrggbb" keeps only pixels near that colour. By default its sides
    are flat and its rims square. Control roundness and taper with round and edge.
  body.tubes(paint, view, depth=y, box=(x0,z0,x1,z1), radius=None)
    Sweep the measured centre lines. Depth can be constant or a series of (z,y) pairs from a second view.
  VIEWS.spans(view, "v" or "u", box) returns [(position, low, high)] if you need raw measurements. VIEWS.size is (W,D,H).
Primitives in world coordinates:
  box(center,size,m,bevel=0|"auto",rotation=(rx,ry,rz)), cylinder(center,axis,radius,length,m,n=24,bevel=0),
  turn(center,axis,[(offset,radius),...],m,n=24), pipe(points,radius,m,n=12), loft(rings,m),
  shell(center,axis,profile,wall,m), patch(grid,thickness,m),
  ball(center,radius,m), bore(center,axis,radius,length) and
  slot(center,axis,along,length,width,depth) cut holes, mirror(newName) copies across X=0 with its own pivot,
  array(count,axis,center) repeats in place.
finish()   # once, last. Runs the Standard Material Process (UV check, geometry bakes, layered PBR maps).
Script limits: import only bpy, bmesh, mathutils, math, random, numpy and studio_forms. No open/eval/exec/getattr, no dunder attributes, no os/sys, no bpy.ops.wm/script/import_*/export_*, no handlers, drivers or text blocks. A script that breaks this is not run and the error names the line.

What to model and what to leave to the material process: anything that changes the silhouette, has thickness, an opening,
or moves is geometry. Author surfaces explicitly using per-part layers and masks from core_daemon/data/materials.json.
Use a painted_surface layer only with a dedicated, evenly lit, front-facing material sample.
First preview geometry to receive per-part measurements
(shading-removed colours, size, curvature/AO stats, touching parts, and concept crops), then author an explicit stack
for every part via params.materials in asset_preview. Each part is checked against its concept crop under neutral light
and sent back with images and numbers if it fails; duplicate stacks across visibly different parts are rejected outright.

After each preview read check.turnaround.sheetPath: drawing, model and difference for each view, then two oblique
renders next to the concept. Red is drawing the model does not cover, cyan is model outside the drawing.
check.turnaround.hints lists the largest regions as boxes in that view's metres, fix those first.
check.turnaround.ready says whether every trusted view matches at 90 or better. A back or top drawing that disagrees
with front and side is not trusted and not a target. ready only says the outlines agree: a block that fills every
outline passes it. So check.review is a second, independent look: another model that never saw your drawings or
script compares the concept with two oblique renders, scores shape, surface and clean from 1 to 10 and lists up to
three defects. It costs the user a model call, so it runs only on a preview whose outlines agree with the
drawings (check.turnaround.ready) and that has no check.blockers; until then check.review is absent and you work
from the per-view differences and hints. asset_deliver refuses a revision that is not ready, whose review shape
is below 6 or that has no review. Once check.review arrives, fix check.review.defects first: round what the object
shows as round, give each part its own shape instead of a stand-in box or tube. When check.review.available is false
the review could not run (reason says why): asset_deliver runs it again for that revision, without a preview. If it
still cannot run, stop and tell the user the reason. Your own look at the renders does not take its place.
If the previews run out first, stop and tell the user what
still fails: every revision stays in the job for them to inspect, and only they can accept one below a bar, in the
desktop panel. check.warnings reports parts that float or intersect.
A preview takes well under a minute, so iterate instead of over-planning. To change numbers only, pass
params.parameters and read them as PARAMS["name"] in the script.""" + JOINTS_GUIDE + """
Deliver with asset_deliver(job_id, params={review:{PartName:"what you verified; what remains inferred"}}).
Review every inventory entry. The drawings are inferred views, so never report them as independent validation.
"""

def compact_textures(path):
    """Avoid duplicate Unreal texture assets for identical glTF sampler/image pairs."""
    from .motion_edit import _dump_glb, _load_glb

    doc = _load_glb(path)
    gltf = doc.gltf
    entries = gltf.get("textures", [])
    # Extensions with their own texture references need extension-specific remapping.
    supported = {
        "KHR_materials_unlit",
        "KHR_materials_emissive_strength",
        "KHR_materials_ior",
        "KHR_materials_transmission",
        "KHR_materials_volume",
        "KHR_texture_transform",
        "KHR_mesh_quantization",
        "KHR_lights_punctual",
    }
    if not entries or set(gltf.get("extensionsUsed", [])) - supported:
        return
    unique, indices, remap = [], {}, []
    for entry in entries:
        key = json.dumps(entry, sort_keys=True)
        if key not in indices:
            indices[key] = len(unique)
            unique.append(entry)
        remap.append(indices[key])
    if len(entries) == len(unique):
        return
    for mat in gltf.get("materials", []):
        ext = mat.get("extensions", {})
        for owner in (
            mat,
            mat.get("pbrMetallicRoughness", {}),
            ext.get("KHR_materials_transmission", {}),
            ext.get("KHR_materials_volume", {}),
        ):
            for name, info in owner.items():
                if (
                    name.endswith("Texture")
                    and isinstance(info, dict)
                    and "index" in info
                ):
                    info["index"] = remap[info["index"]]
    gltf["textures"] = unique
    path.write_bytes(_dump_glb(doc))


def _folder(store, key):
    if not isinstance(key, str) or not re.fullmatch(r"sa_[0-9a-f]{20}", key):
        raise Problem(422, "Expected a single-concept job_id")
    return store.exports / "single_assets" / key


def _save(root, state):
    shared_files.write_text(root / "job.json", json.dumps(state, ensure_ascii=False, allow_nan=False, indent=2))


def _read(root):
    if not (root / "job.json").is_file():
        raise Problem(404, "Single-concept job missing")
    return json.loads(shared_files.read_text(root / "job.json"))


@contextmanager
def _editing(root):
    from .component_sheets import _owner_exited

    lock = root / "active"
    if not root.is_dir():
        raise Problem(404, "Single-concept job missing")
    if lock.is_file():
        try:
            pid = int(lock.read_text("ascii"))
        except (ValueError, OSError):
            pid = 0
        if _owner_exited(pid):
            lock.unlink(missing_ok=True)
    try:
        with lock.open("x") as f:
            f.write(str(os.getpid()))
    except FileExistsError as exc:
        raise Problem(
            409, "Job busy. Poll asset_status before submitting another change."
        ) from exc
    try:
        state = _read(root)
        if file_digest(root / "concept.png") != state["sourceSha256"]:
            raise Problem(409, "The input changed. Start a new job.")
        yield state
    finally:
        lock.unlink(missing_ok=True)


def _public(state):
    usage = state["usage"]
    # The independent review is the product's wait, not the agent's work: it does not spend the time budget.
    elapsed = round(
        max(0, state.get("finishedAt", time.time()) - state["createdAt"] - usage.get("reviewSeconds", 0)
            - state.get("waitedSeconds", 0)), 2
    )
    left = max(0, round(state["timeBudget"] - elapsed))
    completed = state["stage"] == "completed"
    current = (
        state["revisions"][state["selectedRevision"] - 1]
        if state["revisions"]
        else None
    )
    # A revision that fails a mesh check or misses its drawings cannot be delivered. With
    # previews left it gets another round, without any the agent reports back to the user.
    # One that fails only on its joints is fixed by declaring them again, which costs no preview.
    deliverable = any(_deliverable(state, row) for row in state["revisions"])
    stuck = [row["revision"] for row in state["revisions"] if _motion_only(state, row)]
    unreviewed = _awaits_review(state)
    spent = len(state["revisions"]) >= state["maxPreviews"]
    # Reserve time for inspecting the selected preview, describing each part
    # and building engine packages. This is an advisory, never a delivery cutoff.
    reserve = min(150, 45 + 7 * len(current["inventory"])) if current else 45
    if completed:
        next_step = "complete"
    elif not current and state["turnaround"]["status"] == "needed":
        next_step = "asset_views"
    elif not current:
        next_step = "asset_preview"
    elif _motion_only(state, current):
        next_step = "declare_joints"
    elif unreviewed:
        next_step = "review_and_deliver"
    elif stuck and not deliverable:
        next_step = "declare_joints"
    elif not deliverable:
        next_step = "report_to_user" if spent else "asset_preview"
    elif left <= reserve or spent:
        next_step = "review_and_deliver"
    elif not _deliverable(state, current):
        next_step = "asset_preview"
    else:
        next_step = "review"
    delivery_block = state.get("delivery") or {}
    texels_pm = delivery_block.get("texelsPerMetre")
    if texels_pm is None and current:
        texels_pm = (current.get("check") or {}).get("texelsPerMetre")
    return {
        **state,
        "texelsPerMetre": texels_pm,
        "elapsedSeconds": elapsed,
        "remainingSeconds": left,
        "suggestedStep": next_step,
        "jointsOnlyRevisions": stuck,
        "awaitsReview": {"revision": unreviewed["revision"], "reason": unreviewed["check"]["review"]["reason"]}
        if unreviewed else None,
        "staleRevisions": [row["revision"] for row in state["revisions"] if not _current(state, row)],
        "reviewReserveSeconds": reserve,
        "imageBudgetAvailable": not completed
        and left >= 100
        and usage["imageCalls"] < state["maxImageCalls"],
        "overBudget": elapsed > state["timeBudget"],
    }


def _current(state, row):
    """Built from the drawings the job holds now, not from ones that were replaced."""
    held = state["turnaround"].get("sha256")
    return row.get("drawings", held) == held


def not_reviewed_reason(check):
    """Why a revision has no review: what has to be right first is not, or nothing else is known."""
    if not check["turnaround"]["ready"]:
        return tr("轮廓还没有对上图纸，对上之后才做模型评审")
    if check["blockers"]:
        return tr("网格检查没有通过，通过之后才做模型评审")
    return tr("这一版没有做模型评审")


def _worth_reviewing(check):
    """The review costs the user a model call and up to a minute, so it only looks at a revision that could be
    delivered: no failed mesh check and outlines that agree with the drawings."""
    return not check["blockers"] and check["turnaround"]["ready"]


def _has_review(row):
    return row["check"].get("review", {}).get("available", False)


def _passes_review(row):
    """A due review has run and found the shape good enough. One that is not due leaves the revision to the bar it missed."""
    return not _worth_reviewing(row["check"]) or (_has_review(row) and row["check"]["review"]["pass"])


def _moves(row):
    """Every declared joint is clear over its declared range, and an articulated job declared one."""
    return (row["check"].get("joints") or {}).get("ready") is not False


def _shaped(state, row):
    """No failed mesh check, every trusted view of the current drawings matches, and the independent review
    finds the shape good enough."""
    return _worth_reviewing(row["check"]) and _current(state, row) and _passes_review(row)


def _unreviewed(state, row):
    """Only the review is missing: it was due and could not run. It can run again without a preview."""
    return (_worth_reviewing(row["check"]) and _current(state, row) and not _has_review(row) and _moves(row)
            and row["check"].get("materialReport", {}).get("status") != "awaiting_authored_materials")


def _awaits_review(state):
    """The revision whose review the job waits for: the selected one, or the latest one when none can be delivered. None
    when it waits for something else."""
    rows = state["revisions"]
    if not rows:
        return None
    current = rows[state["selectedRevision"] - 1]
    if _unreviewed(state, current):
        return current
    if any(_deliverable(state, row) for row in rows):
        return None
    return next((row for row in reversed(rows) if _unreviewed(state, row)), None)


def review_again(public):
    """What an agent does about the revision that waits for its review, or nothing."""
    if not (waits := public["awaitsReview"]):
        return ""
    index = waits["revision"]
    return (f"Revision {index} matches the drawings and lacks only its independent review, which could not run ({waits['reason']}). "
            f"asset_deliver(job_id, params={{revision:{index}, review:{{PartName:'what you verified; what remains inferred'}}}}) "
            "runs the review again without a preview. If it still cannot run, stop and tell the user the reason.")


def lost_sheet(store, state):
    """The request for a sheet that may have been charged without an answer: its id and what the person reads, or None. The
    retry of a person who read it agrees to pay for the next one."""
    from .turnaround_draw import unanswered

    asked = state["turnaround"].get("asked")
    if state["stage"] == "completed" or not (reason := picture_request.undecided(store, asked)):
        return None
    return asked["task"], unanswered(reason)


def waiting_for(store, state, undrawn):
    """What the person has to know before the job can go on, or None. `undrawn()` says why nobody draws views here."""
    lost = lost_sheet(store, state)
    if lost and state["turnaround"]["status"] != "ready":
        return lost[1]  # that is why there are no drawings
    return "\n\n".join(filter(None, (lacks(state, undrawn), lost and lost[1]))) or None


def lacks(state, undrawn):
    """What the job cannot go on without, apart from a decision about a lost sheet, or None."""
    from .model_critic import localize_reason

    if state["stage"] == "completed":
        return None
    block = state["turnaround"]
    if block["status"] != "ready":
        return block.get("problem") or undrawn()
    if row := _awaits_review(state):
        return tr("第 {revision} 版还缺模型评审：{reason}。处理后重试会重新评审，不用重新建模；也可以对照原图确认后直接按这一版交付。",
                  revision=row["revision"], reason=localize_reason(row["check"]["review"]["reason"]))
    return None


def _write_off(block):
    """Nobody waits for the lost sheet any more. It may have been charged, so it counts with the next one."""
    block["asked"] = None
    block["lost"] = block.get("lost", 0) + 1


def consent(store, key, lost):
    """The person retries after reading that the sheet of the request `lost` is drawn, and charged, once more."""
    root = _folder(store, key)
    with _editing(root) as state:
        block = state["turnaround"]
        if (block.get("asked") or {}).get("task") == lost:
            _write_off(block)
            _save(root, state)


def reopen(store, key):
    """Take up a job whose agent stopped, on the person's request. Returns whether there is something to go on with:
    a job that used up what it may spend has to start again."""
    root = _folder(store, key)
    with _editing(root) as state:
        block = state["turnaround"]
        drawing = block["status"] != "ready"
        if state["stage"] == "completed" or (
                state["usage"]["imageCalls"] >= state["maxImageCalls"] if drawing else
                len(state["revisions"]) >= state["maxPreviews"]
                and not any(_unreviewed(state, row) or _deliverable(state, row) for row in state["revisions"])):
            return False
        block.pop("problem", None)
        state.pop("turnId", None)
        # Waiting for the person is not work.
        state["waitedSeconds"] = round(state.get("waitedSeconds", 0) + time.time() - (root / "job.json").stat().st_mtime, 2)
        _save(root, state)
        return True


def _deliverable(state, row):
    return _shaped(state, row) and _moves(row)


def _motion_only(state, row):
    """Its joints can be declared again without a preview, whether or not its review could run."""
    return (_worth_reviewing(row["check"]) and _current(state, row) and not _moves(row)
            and (_passes_review(row) or not _has_review(row)))


def _redeclare_hint(index):
    return (f"asset_preview(job_id, params={{revision:{index}, joints:{{...}}}}) checks revision {index} again "
            "without a build and costs no preview")


def _motion_problem(motion):
    """Which joints collide where, in words an agent can act on."""
    unit = {"hinge": "deg", "spin": "deg", "slide": "m"}
    rows = [r for r in motion["joints"] if r.get("verified") and r.get("hits")]
    text = "; ".join(
        f"{r['name']} hits {r['hits'][0]['with']} from {r['hits'][0]['from']:g} {unit[r['type']]}, clear over "
        f"[{r['range'][0]:g}, {r['range'][1]:g}] of the declared [{r['declaredRange'][0]:g}, {r['declaredRange'][1]:g}]"
        for r in rows)
    if not rows:
        return "the job is articulated and the revision declares no moving joint."
    return text + ". Narrow each range to its clear range, or move the part or its origin."


def brief(public):
    """What an agent needs back: full checks for the selected revision only.

    Every revision stays on disk and in the desktop panel. Repeating all of
    them in each reply would crowd out the one the agent is working on.
    """
    chosen = public.get("selectedRevision")
    rows = []
    for row in public["revisions"]:
        if row["revision"] == chosen:
            rows.append(row)
            continue
        check = row["check"]
        compared = check["turnaround"]
        rows.append({
            "revision": row["revision"],
            "sheet": row["sheet"],
            "triangles": check["triangles"],
            "blockers": check["blockers"],
            "buildSeconds": row["buildSeconds"],
            "match": {view: v["match"] for view, v in compared["views"].items()},
            "reviewShape": check.get("review", {}).get("shape"),
        })
    return {**public, "revisions": rows}


def _keys(p, allowed):
    if unknown := p.keys() - set(allowed):
        raise Problem(422, "Unknown parameters " + str(sorted(unknown)))


def _descriptions(p):
    if (
        not isinstance(p, dict)
        or not 1 <= len(p) <= 40
        or not all(
            isinstance(k, str)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", k)
            and isinstance(v, str)
            and 3 <= len(v.strip()) <= 1000
            for k, v in p.items()
        )
    ):
        raise Problem(422, "Use {NodeName:'specific observation'} for 1..40 items")
    return p


def create(store, p, name=None, *, turn_id=None, draft_id=None):
    _keys(
        p,
        (
            "reference",
            "quality",
            "engine",
            "time_budget_seconds",
            "triangle_budget",
            "usage",
            "articulated",
        ),
    )
    mode = p.get("quality", "balanced")
    engine = p.get("engine", "all")
    if mode not in tuple(MODES) or engine not in ("all", "unity", "godot", "unreal"):
        raise Problem(
            422, "Use quality quick/balanced/premium and engine all/unity/godot/unreal"
        )
    seconds, calls, previews, budget = MODES[mode]
    seconds = p.get("time_budget_seconds", seconds)
    budget = p.get("triangle_budget", budget)
    if (
        type(seconds) is not int
        or not 30 <= seconds <= 7200
        or type(budget) is not int
        or not 256 <= budget <= 2000000
    ):
        raise Problem(422, "Invalid budget. Use 30..7200 s and 256..2000000 triangles")
    if type(p.get("articulated", False)) is not bool or not isinstance(
        p.get("usage", ""), str
    ):
        raise Problem(422, "articulated must be boolean and usage must be text")
    src = local_file(p.get("reference"), image=True)
    start = time.time()
    ident = "sa_" + uuid4().hex[:20]
    root = _folder(store, ident)
    root.mkdir(parents=True)
    concept = root / "concept.png"
    with Image.open(src) as image:
        if image.format == "PNG":
            shutil.copyfile(src, concept)
        else:
            image.convert("RGBA").save(concept)
    try:
        concept_check = concept_guide.check(concept, store=store, use_vision=False)
    except Exception as exc:
        concept_check = {"ok": False, "error": str(exc), "findings": []}
    state = {
        "id": ident,
        "name": name or "Concept",
        "stage": "planning",
        "quality": mode,
        "engine": engine,
        "createdAt": start,
        "conceptPath": str(concept),
        "conceptCheck": concept_check,
        "sourceSha256": file_digest(concept),
        "unobserved": "The concept fixes one camera. Other views, hidden detail and real dimensions are inferred.",
        "timeBudget": seconds,
        "triangleBudget": budget,
        "maxImageCalls": calls,
        "maxPreviews": previews,
        "purpose": str(p.get("usage") or "").strip(),
        "articulated": p.get("articulated", False),
        "usage": {
            "imageCalls": 0,
            "imageSeconds": 0,
            "previews": 0,
            "cacheHits": 0,
            "buildSeconds": 0,
            "reviewSeconds": 0,
        },
        "revisions": [],
        **({"turnId": str(turn_id).strip()} if str(turn_id or "").strip() else {}),
        **({"draftId": str(draft_id).strip()} if str(draft_id or "").strip() else {}),
    }
    from . import turnaround

    key = turnaround.key_colour(concept)
    state["turnaround"] = {"status": "needed", "background": key, "prompt": turnaround.prompt(key)}
    _save(root, state)
    from . import projects; projects.record_item(store, "single_asset", ident)
    return _public(state)


def _refuse_repeats(concept, images):
    """Each view is its own drawing: neither the concept picture again nor the picture of another view."""
    from .turnaround_draw import same_picture

    seen = {"the concept picture": concept}
    for view, path in images.items():
        for name, other in seen.items():
            if same_picture(path, other):
                raise Problem(422, f"images.{view} is the same picture as {name}. Draw the {view} view from turnaround.prompt: "
                                   "nothing is modelled without the four drawings.")
        seen[f"images.{view}"] = path


def _views(store, root, state, p):
    from . import projects, turnaround, turnaround_draw

    _keys(p, ("sheet_path", "images", "generate", "swap_front_rear", "notes", "size"))
    sources = [k for k in ("sheet_path", "images", "generate", "swap_front_rear") if p.get(k)]
    if len(sources) != 1:
        raise Problem(422, "Pass exactly one of sheet_path, images, generate:true or swap_front_rear:true")
    notes = p.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 600:
        raise Problem(422, "notes is up to 600 characters of design guidance for the image model")
    sheet, images, crops, source, warning, late = None, None, None, "provided", None, False
    usage = state["usage"]
    block = state["turnaround"]
    block.pop("problem", None)
    size = p.get("size", 1.0)
    if p.get("swap_front_rear"):
        if block["status"] != "ready":
            raise Problem(409, "swap_front_rear turns drawings that are already registered. Pass a sheet first.")
        with np.load(root / "views" / "views.npz") as stored:
            crops = turnaround.swap_front_rear(
                {view: (stored["rgb_" + view], stored["mask_" + view]) for view in turnaround.VIEWS})
        source, warning = block["source"], block.get("warning")
        size = p.get("size", max(block["dimensions"].values()))
    elif p.get("generate"):
        if usage["imageCalls"] >= state["maxImageCalls"]:
            raise Problem(409, "Image budget exhausted. Use the sheet you have or pass your own sheet_path.")
        sheet = root / f"sheet-{usage['imageCalls'] + 1}.png"
        text = turnaround.prompt(block["background"], notes)
        asked = block.get("asked")
        # Flow still has the sheet of an earlier call with other words. It is paid for, so it is fetched and registered first.
        late = bool(asked) and asked["text"] != text and picture_request.standing(store, asked) == "open"

        def record(asked, drawn):
            # A refused request leaves the budget as it was. One that was lost counts when its repeat may be charged too.
            block["asked"] = asked
            usage["imageCalls"] += drawn
            if drawn or asked and asked.get("reason"):
                usage["imageCalls"] += block.pop("lost", 0)
            _save(root, state)

        start = time.monotonic()
        try:
            warning = turnaround_draw.draw(store, root / "concept.png", text, sheet, asked, record,
                                           project=projects.owner(store, "single_asset", state["id"]))
            source = "generated_channel"
        except Problem as exc:
            if exc.code != "IMAGE_GEN_NOT_CONFIGURED":  # that one is looked up whenever the job is shown
                block["problem"] = str(exc)
            raise
        finally:
            usage["imageSeconds"] = round(usage["imageSeconds"] + time.monotonic() - start, 2)
            _save(root, state)
    elif p.get("sheet_path"):
        sheet = local_file(p["sheet_path"], image=True)
    else:
        if not isinstance(p["images"], dict) or set(p["images"]) - set(turnaround.VIEWS):
            raise Problem(422, "images maps front, side, back, top to local files")
        if lacking := [view for view in turnaround.VIEWS if not p["images"].get(view)]:
            raise Problem(422, f"images needs all four views, missing: {', '.join(lacking)}. Draw them from turnaround.prompt: "
                               "nothing is modelled without the four drawings.")
        images = {view: local_file(path, image=True) for view, path in p["images"].items()}
        _refuse_repeats(root / "concept.png", images)
    try:
        result = turnaround.ingest(root / "views", sheet=sheet, images=images, crops=crops, size=size,
                                   concept=root / "concept.png")
    except (Problem, ValueError, IndexError) as exc:
        if p.get("generate"):
            block["problem"] = tr("图像模型画出的四视图无法切分（{exc}）", exc=exc)
            _save(root, state)
        raise
    if crops:
        # The drawings are the ones turned before, read from the other end.
        before = block["consistency"].get("repairs", [])
        result["consistency"]["repairs"] = ([name for name in before if name != "front_rear_swapped"]
                                            if "front_rear_swapped" in before else [*before, "front_rear_swapped"])
    if not crops and picture_request.undecided(store, block.get("asked")):
        _write_off(block)  # there are new drawings, so nobody has to decide about the lost ones
    state["turnaround"] = {
        **block,
        **result,
        "status": "ready",
        "source": source,
        "warning": warning,
        "sha256": file_digest(root / "views" / "views.npz"),
        "provenance": "Inferred views. They guide construction and texture, they are not observations.",
    }
    _save(root, state)
    if late:
        _views(store, root, state, p)  # now the sheet this call asks for


def _structure(glb, inventory):
    """Mesh facts that hold whatever the reference was: names, topology, joins."""
    from .delivery_audit import audit_delivery
    from .quality_render import load_scene

    diag_dir = Path(glb).parent / "diagnostics"
    report = audit_delivery(glb, expected_parts=list(inventory), directional_bounds=True, diagnostics_dir=diag_dir)
    blockers = []
    if report["structure"]["missingParts"]:
        blockers.append("Missing named meshes: " + ", ".join(report["structure"]["missingParts"]))
    for metric in ("degenerateTriangles", "zeroAreaTexturedUVs"):
        if report[metric]:
            blockers.append(f"{metric} = {report[metric]}")
    if report["surfaceMaterials"]["invalidMapCount"]:
        blockers.append("Invalid material maps")
    out = {k: report[k] for k in ("meshCount", "triangles", "bounds", "mappedTextureAreaPct", "materialCount",
                                  "structure", "warnings", "colorChecks", "diagnostics")}
    if report["meshCount"] > 1 and not blockers:
        from .mesh_clearance import measure

        owners = []
        mesh = measure(load_scene(glb, owners=owners)[0], owners)
        out["assembly"] = {"mesh": mesh}
        if mesh["status"] == "ready":
            severe = [("/".join(q["nodes"]), q.get("smallerVolumePct")) for q in mesh["pairs"]
                      if q["state"] in ("contained", "crossing", "uncertain") or q.get("smallerVolumePct", 0) > 20]
            if severe:
                out["warnings"].append("Parts that intersect or sit inside another (share of the smaller volume): "
                                       + ", ".join(n + (f" {v:.1f}%" if v is not None else " (surface only)")
                                                   for n, v in severe[:8]))
            if len(mesh.get("groups", [])) > 1:
                out["warnings"].append("Separate groups of parts do not touch: "
                                       + " | ".join(", ".join(g) for g in mesh["groups"][:6])
                                       + ". Add the joining structure or confirm the gap is intended.")
    out["blockers"] = blockers
    return out


def _motion(store, asset, glb, directory, specs, articulated):
    """check.joints of a revision. Its model carries the same joints, so the viewport can move them."""
    from . import joints

    block = None
    (directory / "joints.jpg").unlink(missing_ok=True)
    if specs or articulated:
        try:
            block = joints.check(glb, specs, articulated=articulated, poses=directory / "joints.jpg")
        except (ValueError, KeyError, IndexError, RuntimeError, OverflowError) as exc:
            moving = [s for s in specs if s["type"] != "fixed"]
            block = {"status": "partial", "ready": not (articulated and not moving), "posesPath": None, "seconds": 0,
                     "joints": [{**s, "range": s.get("declaredRange"), "hits": [], "verified": False,
                                 "reason": "unreadable_model"} if s["type"] != "fixed" else s for s in specs],
                     "warnings": [f"Joints not verified: the model could not be read ({exc})."]}
    store.set_joints(asset, block["joints"] if block else [])
    return block


def _redeclare(store, root, state, row, declared, spin_axes, specs):
    """Same model, other joints: check the motion again in place. No build, no preview spent."""
    check = row["check"]
    before = (check.get("joints") or {}).get("warnings", [])
    block = _motion(store, row["sourceAsset"], store.asset_path(row["sourceAsset"]),
                    (root / row["scriptFile"]).parent, specs, state["articulated"])
    check["warnings"] = [w for w in check["warnings"] if w not in before] + (block["warnings"] if block else [])
    if block:
        check["joints"] = block
    else:
        check.pop("joints", None)
    row.update(joints=declared, spinAxes=spin_axes)
    state["usage"]["jointChecks"] = state["usage"].get("jointChecks", 0) + 1


def _preview(store, root, state, p, build):
    from . import joints
    from .rotation_clearance import axes_for
    from .turnaround_check import compare

    _keys(p, ("script", "script_path", "inventory", "parameters", "spin_axes", "joints", "revision", "materials"))
    previous = state["revisions"][state["selectedRevision"] - 1] if state["revisions"] else {}
    if "revision" in p:
        # Declaring joints again on a revision that is not the selected one.
        if type(p["revision"]) is not int or not 1 <= p["revision"] <= len(state["revisions"]):
            raise Problem(422, "Choose an inspected revision")
        if p.keys() - {"revision", "joints", "spin_axes"}:
            raise Problem(422, "params.revision checks that revision's joints again: pass only joints with it")
        row = state["revisions"][p["revision"] - 1]
        _verify_revision(store, root, row)
        declared = p.get("joints", row.get("joints", {}))
        spin_axes = axes_for(p.get("spin_axes", row.get("spinAxes", {})), row["inventory"])
        _redeclare(store, root, state, row, declared, spin_axes,
                   joints.declare(declared, row["inventory"], modelling=True, spin_axes=spin_axes))
        state["selectedRevision"] = row["revision"]
        _save(root, state)
        return row
    if "script_path" in p and "script" in p:
        raise Problem(422, "Use one script source")
    if "script_path" in p:
        from .agent_cli import current_work_roots

        script = local_file(p["script_path"], within=current_work_roots(store)).read_text(encoding="utf-8-sig")
    elif "script" in p:
        script = p["script"]
    elif previous:
        script = (root / previous["scriptFile"]).read_text(encoding="utf8")
    else:
        raise Problem(422, "Provide params.script_path or params.script")
    if not isinstance(script, str) or not script.strip() or len(script) > 400000:
        raise Problem(422, "Expected a nonempty Blender program up to 400k characters")
    script = script.replace("\r\n", "\n").replace("\r", "\n")
    from .script_check import check_blender_script

    check_blender_script(script)
    inventory = _descriptions(p.get("inventory", previous.get("inventory")))
    # Legacy spin_axes are glTF letters and mean spin joints.
    spin_axes = axes_for(p.get("spin_axes", previous.get("spinAxes", {})), inventory)
    declared = p.get("joints", previous.get("joints", {}))
    specs = joints.declare(declared, inventory, modelling=True, spin_axes=spin_axes)
    params = p.get("parameters", {})
    if not isinstance(params, dict) or any(k.startswith("_studio") for k in params):
        raise Problem(422, "parameters must be an object without reserved _studio keys")
    controls = {**previous.get("parameters", {}), **params}
    from . import material_process as _mat_proc

    raw_materials = p.get("materials")
    if raw_materials is not None:
        try:
            authored_updates = _mat_proc.validate_authored_materials(raw_materials)
        except ValueError as exc:
            raise Problem(422, str(exc)) from exc
        merged_materials = {**(previous.get("materials") or {}), **authored_updates}
    else:
        merged_materials = dict(previous.get("materials") or {})
    views = root / "views" / "views.npz"
    if file_digest(views) != state["turnaround"]["sha256"]:
        raise Problem(409, "Turnaround views changed on disk. Start a new job.")
    signature = hashlib.sha256(script.encode()).hexdigest()
    kernel = (
        file_digest(FORMS)
        + file_digest(FORMS.with_name("studio_views.py"))
        + file_digest(FORMS.with_name("studio_uv.py"))
        + file_digest(FORMS.with_name("studio_bakes.py"))
        + file_digest(FORMS.with_name("studio_materials.py"))
        + file_digest(FORMS.with_name("studio_painted_surface.py"))
        + file_digest(_mat_proc.MATERIALS_JSON)
    )
    # Joints are not part of the build: the same model with other joints is checked again in place.
    key = hashlib.sha256(json.dumps(
        [signature, controls, inventory, kernel, state["turnaround"].get("sha256"), merged_materials],
        sort_keys=True, allow_nan=False).encode()).hexdigest()
    usage = state["usage"]
    for row in state["revisions"]:
        if row["key"] == key:
            _verify_revision(store, root, row)
            if [row.get("joints", {}), row.get("spinAxes", {})] == [declared, spin_axes]:
                usage["cacheHits"] += 1
            else:
                _redeclare(store, root, state, row, declared, spin_axes, specs)
            state["selectedRevision"] = row["revision"]
            _save(root, state)
            return row
    if len(state["revisions"]) >= state["maxPreviews"]:
        raise Problem(409, "Preview budget exhausted. Inspect and deliver the best existing revision.")
    revision = len(state["revisions"]) + 1
    directory = root / f"v{revision}"
    directory.mkdir(exist_ok=True)
    source = directory / "model.py"
    source.write_text(script, encoding="utf8", newline="")
    start = time.monotonic()
    mat_report_path = directory / "material_plan.json"
    crops_dir = directory / "part_crops"
    try:
        build_controls = {
            **controls,
            "_studio_views": str(views),
            "_studio_preview": True,
            "_studio_material_report": str(mat_report_path),
            "_studio_crops_dir": str(crops_dir),
        }
        if merged_materials:
            build_controls["_studio_materials"] = merged_materials
        result, glb = build(script, build_controls, state["name"])
        checked = _structure(glb, inventory)
        dens = _mat_proc.measure_glb_texel_density(glb)
        if dens.get("texelsPerMetre") is not None:
            checked["texelsPerMetre"] = dens["texelsPerMetre"]
        if mat_report_path.is_file():
            checked["materialReport"] = json.loads(mat_report_path.read_text(encoding="utf-8"))
        # Per-part concept check against concept crops whenever authored materials were applied
        mat_rep = checked.get("materialReport") or {}
        if merged_materials and mat_rep.get("status") == "textured":
            part_crops = {}
            for pn, pm in (mat_rep.get("partMeasurements") or {}).items():
                if isinstance(pm, dict) and pm.get("conceptCropPath") and Path(pm["conceptCropPath"]).is_file():
                    mpath = pm.get("conceptCropMaskPath")
                    if mpath and Path(mpath).is_file():
                        part_crops[pn] = {"rgbPath": pm["conceptCropPath"], "maskPath": mpath}
                    else:
                        part_crops[pn] = pm["conceptCropPath"]
            if part_crops:
                checked["materialCheck"] = _mat_proc.run_part_concept_check(
                    glb,
                    mat_rep.get("materialPlan") or merged_materials,
                    part_crops,
                    directory / "material_check",
                    store=store,
                )
        checked["turnaround"] = compare(glb, root / "views", directory, root / "concept.png",
                                        state["turnaround"]["consistency"].get("trusted", ("front", "side")))
    finally:
        built = time.monotonic() - start
        usage["buildSeconds"] = round(usage["buildSeconds"] + built, 2)
        usage["attempts"] = usage.get("attempts", 0) + 1
        _save(root, state)
    if state["articulated"] and checked["meshCount"] < 2:
        checked["blockers"].append("Articulation requires multiple independently named meshes")
    if motion := _motion(store, result["asset"]["id"], glb, directory, specs, state["articulated"]):
        checked["joints"] = motion
        checked["warnings"] += motion["warnings"]
    if _worth_reviewing(checked):
        _review(store, root, state, checked, glb)
    row = {
        "revision": revision,
        # Revisions belong to the drawings they were built from and checked against.
        "drawings": state["turnaround"].get("sha256"),
        "key": key,
        "scriptFile": source.relative_to(root).as_posix(),
        "scriptSha256": signature,
        "kernelSha256": kernel,
        "elapsedSeconds": _public(state)["elapsedSeconds"],
        "buildSeconds": round(built, 1),
        "inventory": inventory,
        "joints": declared,
        "spinAxes": spin_axes,
        "parameters": controls,
        "materials": merged_materials,
        "sourceAsset": result["asset"]["id"],
        "sha256": file_digest(glb),
        "sheet": checked["turnaround"]["sheetPath"],
        "check": checked,
    }
    usage["previews"] += 1
    state["revisions"].append(row)
    state["selectedRevision"] = revision
    state["stage"] = "review"
    _save(root, state)
    return row


def _review(store, root, state, check, glb):
    from .model_critic import review

    check["review"] = review(store, glb, root / "concept.png")
    state["usage"]["reviewSeconds"] = round(state["usage"].get("reviewSeconds", 0) + check["review"]["seconds"], 2)


def _verify_revision(store, root, row):
    model = store.asset_path(row["sourceAsset"])
    script = root / row["scriptFile"]
    if not model.is_file() or file_digest(model) != row["sha256"]:
        raise Problem(409, "Model digest mismatch")
    if not script.is_file() or file_digest(script) != row["scriptSha256"]:
        raise Problem(409, "Previous recipe changed")



def _deliver(store, root, state, p):
    from .game_asset import build_game_asset

    _keys(p, ("revision", "review"))
    index = p.get("revision", state.get("selectedRevision"))
    if type(index) is not int or not 1 <= index <= len(state["revisions"]):
        raise Problem(422, "Choose an inspected revision")
    row = state["revisions"][index - 1]
    review = _descriptions(p.get("review"))
    if review.keys() != row["inventory"].keys():
        raise Problem(422, "Address every inventory entry in review")
    left = state["maxPreviews"] - len(state["revisions"])
    others = [r["revision"] for r in state["revisions"] if _deliverable(state, r)]
    fixable = [r["revision"] for r in state["revisions"] if _motion_only(state, r)]
    stuck = (f"Revision {fixable[-1]} fails only on its joints: declare them again, "
             + _redeclare_hint(fixable[-1]) + ".") if fixable else ""
    waits = _awaits_review(state)
    if waits and waits is not row:
        stuck = (f"Revision {waits['revision']} matches the drawings and lacks only its independent review: call asset_deliver "
                 f"with revision:{waits['revision']}, which runs the review again without a preview.")
    if row["check"]["blockers"]:
        raise Problem(
            422,
            "Correct the failed checks before delivery." + (stuck and " " + stuck),
            extra={"blockers": row["check"]["blockers"]},
        )
    if not _current(state, row):
        raise Problem(
            409,
            f"Revision {index} was built from drawings that have since been replaced. "
            + (f"Revision {others[-1]} matches the current drawings, deliver that one." if others
               else stuck if stuck else f"Preview its script again to build it from the current drawings, {left} previews remain."
               if left > 0 else "No previews remain. Tell the user and stop: the revisions stay in the job."),
            extra={"previewsLeft": max(0, left), "readyRevisions": others},
        )
    compared = row["check"]["turnaround"]
    accepted = state.get("accepted", {}).get("revision") == index
    if not compared["ready"] and not accepted:
        from .turnaround_check import READY

        short = {view: compared["views"][view]["match"] for view in compared["trustedViews"]
                 if compared["views"][view]["match"] < READY}
        raise Problem(
            409,
            f"Revision {index} is not ready: " + ", ".join(f"{view} matches at {match}" for view, match in short.items())
            + f", and delivery needs {READY:.0f} in every trusted view. "
            + (f"Revision {others[-1]} is ready, deliver that one or keep correcting." if others
               else stuck if stuck else f"Correct check.turnaround.hints and preview again, {left} previews remain." if left > 0
               else "No previews remain. Tell the user which views still differ and stop: the revisions stay in the "
                    "job, and the user can accept one as it is in the desktop panel."),
            extra={"belowReady": short, "previewsLeft": max(0, left), "readyRevisions": others},
        )
    motion = row["check"].get("joints") or {}
    if motion.get("ready") is False and not accepted:
        raise Problem(
            409,
            f"Revision {index} cannot ship because its moving parts fail: " + _motion_problem(motion)
            + " Declaring joints again is free: " + _redeclare_hint(index) + "."
            + (f" Revision {others[-1]} passes every bar and can be delivered instead." if others else ""),
            extra={"joints": {r["name"]: {k: r[k] for k in ("declaredRange", "range", "hits")}
                              for r in motion["joints"] if r.get("hits")}, "readyRevisions": others},
        )
    from . import deliver as _deliver_mod, material_process as _mat_proc

    if state.get("category"):
        budget_policy = _deliver_mod.resolve_budget(state["category"], state.get("platform") or "pc")
    else:
        budgets_cfg = _deliver_mod.load_game_budgets()
        plat = str(state.get("platform") or budgets_cfg.get("defaultPlatform") or "pc").strip().lower()
        budget_policy = {
            "texelDensity": int((budgets_cfg.get("texelDensity") or {}).get(plat, 1024)),
            "texMax": 4096 if plat == "pc" else 2048,
        }

    mat_rep = (row.get("check") or {}).get("materialReport") or {}
    if mat_rep.get("status") == "awaiting_authored_materials":
        missing = mat_rep.get("missingParts") or []
        raise Problem(
            422,
            "Delivery refused: missing authored material stack for part(s): "
            + ", ".join(missing)
            + ". Inspect check.materialReport.partMeasurements and call asset_preview with params.materials.",
            extra={"missingParts": missing, "partMeasurements": mat_rep.get("partMeasurements") or {}},
        )
    mat_check = (row.get("check") or {}).get("materialCheck") or {}
    if mat_check and not mat_check.get("passed", True) and not accepted:
        dup_msgs = [d.get("reason", "") for d in (mat_check.get("duplicateErrors") or [])]
        fail_parts = [f.get("part") for f in (mat_check.get("failedParts") or [])]
        raise Problem(
            422,
            "Delivery refused: per-part material check failed"
            + (f" for {', '.join(fail_parts)}" if fail_parts else "")
            + (". " + " ".join(dup_msgs) if dup_msgs else "")
            + ". Revise the failing part stacks or record a per-part intended_difference reason.",
            extra={
                "failedParts": mat_check.get("failedParts") or [],
                "duplicateErrors": mat_check.get("duplicateErrors") or [],
            },
        )

    _verify_revision(store, root, row)
    if _worth_reviewing(row["check"]) and not _has_review(row) and not accepted:
        # It could not run when the revision was built. The revision is the same, so only the review is repeated.
        _review(store, root, state, row["check"], store.asset_path(row["sourceAsset"]))
        _save(root, state)
    critic = row["check"].get("review") or {"available": False, "reason": not_reviewed_reason(row["check"])}
    if not _passes_review(row) and not accepted and not critic["available"]:
        raise Problem(
            409,
            f"Revision {index} has no independent review ({critic['reason']}), and delivery needs one. "
            + (f"Revision {others[-1]} passes, deliver that one." if others
               else "Stop and tell the user the reason. Once it is dealt with, call asset_deliver again: it repeats the "
                    "review only, without a preview. The user can also deliver this revision as it is in the desktop panel."),
            code="REVIEW_UNAVAILABLE",
            extra={"review": critic, "previewsLeft": max(0, left), "readyRevisions": others},
        )
    if not _passes_review(row) and not accepted:
        found = " ".join(f"{n}) {d}" for n, d in enumerate(critic["defects"], 1))
        raise Problem(
            409,
            f"Revision {index} fails the independent review: shape {critic['shape']}/10, and delivery needs "
            f"{critic['bar']}. " + (f"Defects: {found} " if found else "")
            + (f"Revision {others[-1]} passes, deliver that one or keep correcting." if others
               else stuck if stuck else f"Fix the defects and preview again, {left} previews remain." if left > 0
               else "No previews remain. Tell the user what the review found and stop: the revisions stay in the "
                    "job, and the user can accept one as it is in the desktop panel."),
            extra={"review": {k: critic[k] for k in ("shape", "surface", "clean", "defects", "bar")},
                   "previewsLeft": max(0, left), "readyRevisions": others},
        )

    start = time.monotonic()
    baked_delivery = None
    authored_mats = row.get("materials") or mat_rep.get("materialPlan") or None
    if authored_mats is None:
        mp_file = root / f"v{index}" / "material_plan.json"
        if mp_file.is_file():
            mp_data = json.loads(mp_file.read_text(encoding="utf-8"))
            if isinstance(mp_data.get("materialPlan"), dict) and mp_data["materialPlan"]:
                authored_mats = mp_data["materialPlan"]
    if authored_mats:
        delivery_tex_max = int(budget_policy["texMax"])
        baked_delivery = _mat_proc.bake_glb_materials_for_delivery(
            store.asset_path(row["sourceAsset"]),
            root / f"v{index}" / "delivery_materials.glb",
            budget={
                "texelDensity": budget_policy["texelDensity"],
                "texMax": delivery_tex_max,
            },
            materials=authored_mats,
            timeout=900.0 if delivery_tex_max >= 4096 else 360.0,
            store=store,
        )

    highpoly_asset_id = row["sourceAsset"]
    if baked_delivery and Path(baked_delivery["path"]).is_file():
        hp_base = str(state["name"] or "model").strip().removesuffix(".glb")
        hp_name = tr("{name}（高模）.glb", name=hp_base)
        hp_rec = store.import_path(
            Path(baked_delivery["path"]),
            source="local",
            parent_id=row["sourceAsset"] if row.get("sourceAsset") else None,
            name=hp_name,
            category="scene_prop",
            operation={
                "kind": "highpoly_master",
                "singleAssetId": state["id"],
                "revision": index,
            },
        )
        highpoly_asset_id = hp_rec["id"]

    result = build_game_asset(
        store,
        asset_id=highpoly_asset_id,
        name=state["name"],
        budget=state["triangleBudget"],
        max_passes=1,
        inspect_depth=True,
        joints=motion.get("joints", []),
    )
    if highpoly_asset_id:
        result["highPolyAssetId"] = highpoly_asset_id
    if state["engine"] in ("unity", "unreal", "all") and not result.get(
        "engineBundlePath"
    ):
        raise Problem(422, "Engine bundle unavailable. Check flat named mesh pivots.")
    exceeded = [item for item in result["lods"] if not item["withinBudget"]]
    if exceeded and exceeded[0]["level"] == 0:
        top = exceeded[0]
        raise Problem(
            422,
            f"Triangle budget exceeded (LOD0 {top['triangles']}/{top['target']}). Check small isolated surfaces "
            "and UV or material seams before simplifying. A lighter inspected revision may also fit.",
            extra={"exceeded": exceeded},
        )
    texels_pm = row["check"].get("texelsPerMetre")
    texture_sets = int(baked_delivery.get("textureSets", 1)) if baked_delivery else 1
    delivered_glb = Path(result["path"]) if result.get("path") else None
    if delivered_glb and delivered_glb.is_file():
        dens = _mat_proc.measure_glb_texel_density(delivered_glb)
        if dens.get("texelsPerMetre") is not None:
            texels_pm = dens["texelsPerMetre"]
        if dens.get("textureSets"):
            texture_sets = int(dens["textureSets"])
    result["texelsPerMetre"] = texels_pm
    result["textureSets"] = texture_sets
    if baked_delivery:
        acc_diffs = dict((mat_check.get("acceptedDifferences") or {}))
        for pn, ent in (authored_mats or {}).items():
            if isinstance(ent, dict) and ent.get("intended_difference"):
                acc_diffs.setdefault(pn, str(ent["intended_difference"]))
        result["materialProcess"] = {
            "atlasSize": baked_delivery["atlasSize"],
            "textureSets": baked_delivery.get("textureSets", texture_sets),
            "bakeSeconds": baked_delivery["bakeSeconds"],
            "materialPlan": baked_delivery.get("materialPlan") or {},
            "acceptedMaterialDifferences": acc_diffs,
        }
    result["modelReview"] = {k: v for k, v in critic.items() if k != "seconds"}
    if not critic["available"]:
        result["warnings"] = [*result.get("warnings", []), (
            f"The independent review did not run ({critic['reason']}), and the user accepted this revision without it."
            if _worth_reviewing(row["check"]) else
            "The independent review did not run because the outlines did not match the drawings, and the user "
            "accepted this revision below the outline bar.")]
    if exceeded:
        # A model that is already light cannot always be halved again. The asset is within
        # its budget, so it ships, and the far levels say how close they got.
        result["warnings"] = [*result.get("warnings", []), "Far LODs could not reach their reduced targets: " + ", ".join(
            f"LOD{item['level']} {item['triangles']}/{item['target']}" for item in exceeded)]
    state["usage"]["deliverySeconds"] = round(time.monotonic() - start, 2)
    state.update(
        stage="completed",
        finishedAt=time.time(),
        selectedRevision=index,
        review=review,
        delivery=result,
    )
    _save(root, state)


def accept(store, key, revision):
    """The user ships a revision that misses the outline, review or motion bar. Agents have no action for this.

    The outline bar only measures how closely the model follows its drawings and
    the review is one model's opinion, so the person looking at the model may
    overrule either, or judge the shape where the review could not run. The agent's
    own description of each part stands in for the review it was not allowed to give.
    """
    from .turnaround_check import READY

    root = _folder(store, key)
    with _editing(root) as state:
        if state["stage"] == "completed":
            raise Problem(409, "A delivered job is immutable")
        if type(revision) is not int or not 1 <= revision <= len(state["revisions"]):
            raise Problem(422, "Choose an inspected revision")
        row = state["revisions"][revision - 1]
        compared = row["check"]["turnaround"]
        below = [bar for bar, failed in (("outline", not compared["ready"]),
                                         ("review", not _passes_review(row)), ("motion", not _moves(row))) if failed]
        if not below or not _current(state, row) or row["check"]["blockers"]:
            raise Problem(409, "Only a revision of the current drawings that passes every check except the "
                               "outline, review or motion bar can be accepted")
        state["accepted"] = {"revision": revision, "at": time.time(), "below": below}
        if "outline" in below:
            state["accepted"]["belowReady"] = {view: compared["views"][view]["match"] for view in
                                               compared["trustedViews"] if compared["views"][view]["match"] < READY}
        if "review" in below:
            state["accepted"]["belowReview"] = {k: row["check"]["review"][k] for k in
                                                (("shape", "bar") if _has_review(row) else ("reason",))}
        if "motion" in below:
            # The package ships each joint's clear range and records the declared one beside it.
            state["accepted"]["belowMotion"] = {r["name"]: {k: r[k] for k in ("declaredRange", "range")}
                                                for r in row["check"]["joints"]["joints"] if r.get("hits")}
        missed = [f"the {bar} bar" for bar in below if bar != "review" or _has_review(row)]
        how = " and ".join([*(["below " + " and ".join(", ".join(missed).rsplit(", ", 1))] if missed else []),
                            *(["without an independent review"] if "review" in below and not _has_review(row) else [])])
        try:
            _deliver(store, root, state, {"revision": revision, "review": {
                name: (f"Accepted by the user {how}, not reviewed by the agent. Built as: " + text)[:1000]
                for name, text in row["inventory"].items()}})
        except Problem:
            # Nothing shipped, so nothing was accepted.
            state.pop("accepted")
            raise
        # The time between the agent stopping and the user accepting is waiting, not work.
        state["finishedAt"] = (state["createdAt"] + state["revisions"][-1]["elapsedSeconds"]
                               + state["usage"].get("reviewSeconds", 0) + state.get("waitedSeconds", 0)
                               + state["usage"]["deliverySeconds"])
        _save(root, state)
        return _public(state)


def run(store, action, key, params, build=None):
    root = _folder(store, key)
    if action == "asset_status":
        _keys(params, ())
        return _public(_read(root))
    with _editing(root) as state:
        if state["stage"] == "completed":
            if (
                action == "asset_deliver"
                and params.keys() <= {"revision", "review"}
                and params.get("review") == state["review"]
                and (
                    params.get("revision", state["selectedRevision"])
                    == state["selectedRevision"]
                )
            ):
                delivery = state["delivery"]
                if file_digest(store.resolve(delivery["path"])) != delivery["lods"][0]["sha256"]:
                    raise Problem(409, "Delivered model changed")
                return _public(state)
            raise Problem(409, "A delivered job is immutable")
        if action == "asset_views":
            _views(store, root, state, params)
        elif action == "asset_preview":
            if state["turnaround"]["status"] != "ready":
                raise Problem(409, "Call asset_views first: nothing is modelled without the four drawings.")
            _preview(store, root, state, params, build)
        elif action == "asset_deliver":
            _deliver(store, root, state, params)
        else:
            raise Problem(422, "Unknown action")
        return _public(state)
