"""The drawing child graph: draw, sheetcheck, blueprint (one component per run), and the hidden node that waits for it."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from PIL import Image

from ... import component_sheets, media
from ...i18n import tr
from ...store import Problem
from .. import gates
from ..types import ChildSpec, InterruptRequest, ResumeDecision, State
from . import agent_step
from .plan import BACKENDS, PRIMITIVES, _file_sha, backend_options, reference_ref, representative, size_text

CROP_MARGIN = 0.12
CROP_MIN_SIDE = 768
CROP_MAX_SIDE = 2048
POLL_SECONDS = 0.25
DRAW_TIMEOUT = 900.0
DEFAULT_REWORK = 2
STATUSES = ("yes", "no", "unsure")


def max_rework() -> int:
    try:
        return int(gates.context().policy()["maxRework"])
    except RuntimeError:
        return DEFAULT_REWORK


# ---------------------------------------------------------------- draw


def size_of(component: dict[str, Any]) -> list[float]:
    """Use the same real instance as the contract, even when copies differ in proportion."""
    if not component.get("placements"):
        return [1.0, 1.0, 1.0]
    return [round(max(v, 0.001), 4) for v in representative(component)["sizeYUp"]]


def _crop_box(component: dict[str, Any]) -> list[float] | None:
    return component.get("cropBox") or (
        representative(component).get("imageBox") if component.get("placements") else None
    )


def _can_build_directly(comp: dict[str, Any], concept: Path, box: list[float], crop: Path) -> bool:
    """Require an explicit judgement and usable original pixels before skipping a sheet."""
    primitive = comp.get("primitive") in PRIMITIVES
    if not primitive and (comp.get("cropSufficient") is not True or comp.get("thin")):
        return False
    if (comp.get("backend") not in (None, "blender")
            or comp.get("joint") or comp.get("embedIn") or comp.get("inferred") or not comp.get("placements")
            or len(comp.get("details") or []) > 2):
        return False
    with Image.open(concept) as image:
        if min((box[2] - box[0]) * image.width, (box[3] - box[1]) * image.height) < (16 if primitive else 64):
            return False
    with Image.open(crop) as image:
        return any(hi - lo >= 16 for lo, hi in image.getextrema())


def crop_part(concept: Path, box: list[float], folder: Path) -> Path:
    """Enlarged crop of one part from the concept image, with a margin so that edges are not cut."""
    with Image.open(concept) as im:
        image = im.convert("RGB")
    width, height = image.size
    left, top, right, bottom = box
    pad_x, pad_y = (right - left) * CROP_MARGIN, (bottom - top) * CROP_MARGIN
    region = (
        int(max(0.0, left - pad_x) * width), int(max(0.0, top - pad_y) * height),
        math.ceil(min(1.0, right + pad_x) * width), math.ceil(min(1.0, bottom + pad_y) * height),
    )
    piece = image.crop(region)
    scale = min(CROP_MAX_SIDE / max(piece.size), CROP_MIN_SIDE / min(piece.size))
    if scale > 1.0:
        piece = piece.resize((round(piece.width * scale), round(piece.height * scale)), Image.Resampling.LANCZOS)
    target = folder / "crop.png"
    piece.save(target)
    return target


def _details(component: dict[str, Any]) -> list[str]:
    seen = list(dict.fromkeys(d.strip()[:160] for d in component.get("details") or [] if d.strip()))
    return seen[:24]


def _summary(check: dict[str, Any]) -> dict[str, Any]:
    reasons = [component_sheets._failure_reason(check)] if check.get("requiresRegeneration") else []
    reasons += [i["message"] for i in (check.get("projection") or {}).get("issues", [])]
    reasons += [i["message"] for i in (check.get("landmarks") or {}).get("issues", [])]
    return {
        "ok": not check.get("requiresRegeneration"), "verdict": check.get("verdict"),
        "reasons": [r for r in reasons if r], "geometryCeiling": check.get("geometryCeiling"),
        "worstView": check.get("worstView"),
    }


def _wait_set(ctx: Any, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + DRAW_TIMEOUT
    while True:
        data = component_sheets.load_set(ctx.store, job_id)
        if data.get("stage") != "generating":
            return data
        ctx.check_cancelled()
        if time.monotonic() > deadline:
            raise Problem(504, tr("生图模型太久没有画完这一件的四视图"), code="WORKFLOW_DRAW_TIMEOUT")
        time.sleep(POLL_SECONDS)


def _from_set(ctx: Any, data: dict[str, Any], cid: str) -> dict[str, Any]:
    row = next((r for r in data.get("components") or [] if r["id"] == cid), None)
    if row is None:
        errors = "; ".join(e["message"] for e in data.get("errors") or []) or "no sheet was produced"
        raise Problem(502, tr("画 {id} 的四视图失败：{errors}", id=cid, errors=errors), code="WORKFLOW_DRAW_FAILED")
    return {
        "path": row["sheetPath"], "sha256": row["sheetSha256"], "singlePath": row.get("isolationPath"),
        "check": _summary(row["check"]), "jobId": data["id"], "skipped": False,
    }


def draw(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    comp = state["component"]
    concept = state.get("conceptPath")
    folder = ctx.new_dir()
    box = _crop_box(comp)
    crop = crop_part(Path(concept), box, folder) if concept and box else None
    source = crop or (Path(concept) if concept else None)
    round_no = int(state.get("round") or 0) + 1
    base = {"attempts": round_no, "feedback": None, "cropPath": str(crop) if crop else None}
    if source is None:
        return _skipped(ctx, comp, base, tr("没有概念图可以参照，这一件的四视图没有画"))
    feedback = (state.get("sheet") or {}).get("feedback")
    if (round_no == 1 and not feedback and crop and box and ctx.unattended()
            and _can_build_directly(comp, Path(concept), box, crop)):
        ctx.log(f"{comp['id']}: build {comp.get('primitive') or 'part'} directly from crop and dimensions")
        return {"sheet": {**base, "skipped": True, "direct": True, "approved": True}, "round": round_no}
    description = str(comp.get("description") or comp.get("label") or comp["id"])
    if feedback:
        description += f". Fix from the last drawing: {feedback}"
    spec = {
        "id": comp["id"], "label": str(comp.get("label") or comp["id"])[:120], "description": description[:2900],
        "details": _details(comp), "size_y_up": size_of(comp), "top_front": "down",
        "isolate_first": comp.get("backend") in ("tripo", "meshy"),
    }

    def submit() -> str | None:
        target = max(spec["size_y_up"])
        route = media.image_route(ctx.store, cli=state.get("cli"))
        if route == "default":
            return None
        if route == "codex_image":
            detail = (f"{spec['label']} - {spec['description']}. "
                      f"Details: {'; '.join(spec['details'])}. "
                      f"Dimensions in metres (width, height, depth): {spec['size_y_up']}.")
            if crop:
                detail += " The second reference is an enlarged crop of this part."
            prompt = component_sheets.sheet_prompt(detail, top_front=spec["top_front"])
            refs = [Path(concept)] + ([crop] if crop else [])
            result = media.image(ctx, prompt, refs, f"sheet:{comp['id']}:{round_no}", channel=route)
            spec.pop("isolate_first", None)
            spec["sheet_path"] = result["path"]
        return component_sheets.component_views(
            ctx.store, ref_image_path=str(source), components=[spec], target_length=target
        )["id"]

    # Store the job id before polling. A resumed drawing must wait for the same job, not submit another.
    try:
        job_id = ctx.once(f"draw:{comp['id']}:{round_no}", submit)
    except gates.Unsure:
        return _skipped(ctx, comp, base, tr("这一件的四视图没有画成，直接参照概念图建模"))
    if not job_id:
        return _skipped(ctx, comp, base, tr("没有生图模型，这一件的四视图没有画，直接参照概念图建模"))
    done = _wait_set(ctx, job_id)
    sheet = _from_set(ctx, done, comp["id"])
    media.tell(ctx, f"sheet:{comp['id']}:{round_no}", next(r for r in done["components"] if r["id"] == comp["id"]).get("smallerPicture"),
               componentId=comp["id"])
    return {"sheet": {**base, **sheet}, "round": round_no}


def _skipped(ctx: Any, comp: dict[str, Any], base: dict[str, Any], what: str) -> dict[str, Any]:
    ctx.doubt({
        "componentId": comp["id"], "anchor": None, "tried": 0, "tool": "", "nodeId": "draw",
        "what": tr("{label}：{what}", label=comp.get("label") or comp["id"], what=what),
    })
    return {"sheet": {**base, "skipped": True}, "round": base["attempts"]}


def route_draw(state: State) -> str | None:
    return "__end__" if (state.get("sheet") or {}).get("skipped") else None


# ---------------------------------------------------------------- sheetcheck


def sheetcheck(state: State) -> dict[str, Any]:
    sheet = dict(state.get("sheet") or {})
    if sheet.get("skipped"):
        return {"sheet": {**sheet, "check": {"ok": True, "skipped": True, "reasons": []}}}
    if sheet.get("given"):
        # A whole-model sheet of the user: the per-part checks do not apply, it is only identified.
        return {"sheet": {**sheet, "sha256": sheet.get("sha256") or _file_sha(Path(sheet["path"])),
                          "check": {"ok": True, "given": True, "reasons": []}}}
    if (sheet.get("check") or {}).get("ok") is None:
        try:
            check = _summary(component_sheets._sheet_check(
                Path(sheet["path"]), size_y_up=size_of(state["component"]), top_front="down",
            ))
        except ValueError as exc:
            check = {"ok": False, "verdict": "regenerate", "reasons": [str(exc)]}
        sheet["check"] = check
    if not sheet.get("sha256"):
        sheet["sha256"] = _file_sha(Path(sheet["path"]))
    return {"sheet": sheet}


def _sheet_item(state: State) -> dict[str, Any]:
    comp, sheet = state.get("component") or {}, state.get("sheet") or {}
    verdict = sheet.get("verdict") or {}
    check = sheet.get("check") or {}
    bad = not check.get("ok", True) or verdict.get("accept") is False
    warnings = [tr("图面检查：{what}", what=r) for r in check.get("reasons") or []]
    warnings += [tr("核对图纸：{what}", what=r) for r in verdict.get("issues") or []]
    warnings += [tr("不确定：{what}", what=r) for r in verdict.get("unsure") or []]
    image = reference_ref(sheet.get("path"))
    return {
        "id": comp.get("id", ""), "label": comp.get("label") or comp.get("id", ""),
        "imagePath": sheet.get("path") or "", "imageUrl": image or "",
        "status": "error" if bad else ("warning" if warnings else "pending"),
        "meta": {"size": size_text(comp.get("placements") or []), "qty": len(comp.get("placements") or []),
                 "warnings": warnings, "attempts": sheet.get("attempts"), "singlePath": sheet.get("singlePath"),
                 "backend": comp.get("backend"), "backendOptions": backend_options(),
                 **({"recommended": comp["backend"]} if comp.get("backend") else {})},
        "editableFields": {"backend": comp.get("backend")},
    }


def review_sheetcheck(state: State) -> InterruptRequest:
    return _review(state, tr("图面检查没有通过，请看一下"))


def judge_sheetcheck(state: State) -> ResumeDecision:
    check = (state.get("sheet") or {}).get("check") or {}
    if (state.get("sheet") or {}).get("given") or check.get("ok", True) or int(state.get("round") or 0) > max_rework():
        return {"action": "approve"}
    return {"action": "revise", "note": "; ".join(check.get("reasons") or [])}


def _revise(state: State, decision: ResumeDecision) -> dict[str, Any] | None:
    sheet = dict(state.get("sheet") or {})
    if sheet.get("given"):
        return None
    cid = (state.get("component") or {}).get("id", "")
    mine = (decision.get("itemDecisions") or {}).get(cid) or {}
    if decision.get("action") in ("revise", "replan") or mine.get("accept") is False:
        notes = list(dict.fromkeys(filter(None, [decision.get("note"), mine.get("note")])))
        if not notes:
            raise Problem(422, tr("重画部件需要提供修改意见"), code="WORKFLOW_BAD_INPUT")
        sheet["feedback"] = " ".join(notes)
        return {"sheet": sheet}
    return None


def apply_sheetcheck(state: State, decision: ResumeDecision) -> dict[str, Any] | None:
    return _revise(state, decision)


def route_sheetcheck(state: State) -> str | None:
    sheet = state.get("sheet") or {}
    return "draw" if sheet.get("feedback") and not sheet.get("given") else None


# ---------------------------------------------------------------- blueprint


BLUEPRINT_PROMPT = """Check a drawn four-view sheet of ONE part against its concept. Files: concept.png (the whole \
concept), crop.png (the enlarged part; may be missing), sheet.png (2x2: top-left 3/4 view, top-right top view \
with front pointing down, bottom-left front view, bottom-right right view with front pointing left).
Part: {label} - {description}
Answer each item with "yes", "no" or "unsure". Do NOT judge whether it looks similar; count and compare.
1. "copies": how many copies of this part you see in each view. It must be exactly 1 in every view.
2. "direction": does the front of the part in the front view face the same way as the front of the same part in the \
concept?
3. "isolated": is only this part drawn, with no other part of the assembly or the ground around it?
4. "details": for every detail below say whether it is visible in the sheet: {details}
Answer with ONE JSON object, no other text. Example:
{{"copies": {{"iso": 1, "top": 1, "front": 1, "right": 1}}, "direction": {{"status": "yes", "note": ""}}, \
"isolated": {{"status": "yes", "note": ""}}, "details": [{{"detail": "red tip", "status": "unsure", "note": "tiny"}}]}}"""


def _status(raw: Any, what: str) -> dict[str, str]:
    if not isinstance(raw, dict) or raw.get("status") not in STATUSES:
        raise ValueError(f'"{what}" must be {{"status": "yes"|"no"|"unsure", "note": "..."}}')
    return {"status": raw["status"], "note": str(raw.get("note") or "")[:300]}


def check_blueprint(details: list[str]):
    def check(raw: dict[str, Any]) -> dict[str, Any]:
        copies = raw.get("copies")
        if not isinstance(copies, dict) or set(copies) != {"iso", "top", "front", "right"} or not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in copies.values()
        ):
            raise ValueError('"copies" must give a whole number for iso, top, front and right')
        listed = raw.get("details")
        if not isinstance(listed, list) or [d.get("detail") if isinstance(d, dict) else None for d in listed] != details:
            raise ValueError('"details" must have one entry per listed detail, in the same order, with the detail '
                             'text copied exactly')
        return {
            "copies": copies, "direction": _status(raw.get("direction"), "direction"),
            "isolated": _status(raw.get("isolated"), "isolated"),
            "details": [{"detail": d["detail"], **_status(d, d["detail"])} for d in listed],
        }

    return check


def verdict_of(answer: dict[str, Any]) -> dict[str, Any]:
    """Program rule over the model's checklist: only a clear no (or a wrong count) rejects; unsure goes to the doubts."""
    issues: list[str] = []
    unsure: list[str] = []
    wrong = {view: n for view, n in answer["copies"].items() if n != 1}
    if wrong:
        issues.append(f"the sheet shows {wrong} copies of the part in some views (must be 1 in each)")
    for key, label in (("direction", "the part faces the wrong way"), ("isolated", "other parts or ground are drawn")):
        item = answer[key]
        if item["status"] == "no":
            issues.append(f"{label}: {item['note']}".rstrip(": "))
        elif item["status"] == "unsure":
            unsure.append(f"{key}: {item['note']}".rstrip(": "))
    for item in answer["details"]:
        if item["status"] == "no":
            issues.append(f"detail missing: {item['detail']}")
        elif item["status"] == "unsure":
            unsure.append(f"detail unclear: {item['detail']}")
    return {"accept": not issues, "issues": issues, "unsure": unsure, "details": answer["details"]}


GIVEN_PROMPT = """Check a four-view sheet of a WHOLE model that a person drew. It is theirs: you only look. File: \
sheet.png (2x2: top-left 3/4 view, top-right top view, bottom-left front view, bottom-right right view).
Part to look for: {label} - {description}
Answer each item with "yes", "no" or "unsure":
1. "visible": is this part visible in the sheet?
2. "details": for every detail below say whether it can be seen: {details}
Answer with ONE JSON object, no other text. Example:
{{"visible": {{"status": "yes", "note": ""}}, "details": [{{"detail": "red tip", "status": "unsure", "note": "tiny"}}]}}"""


def check_given(details: list[str]):
    def check(raw: dict[str, Any]) -> dict[str, Any]:
        listed = raw.get("details")
        if not isinstance(listed, list) or [d.get("detail") if isinstance(d, dict) else None for d in listed] != details:
            raise ValueError('"details" must have one entry per listed detail, in the same order, with the detail '
                             'text copied exactly')
        return {"visible": _status(raw.get("visible"), "visible"),
                "details": [{"detail": d["detail"], **_status(d, d["detail"])} for d in listed]}

    return check


def verdict_of_given(answer: dict[str, Any]) -> dict[str, Any]:
    """What is not seen in the user's own sheet is no reason to redraw it; every finding is a doubt."""
    issues, unsure = [], []
    if answer["visible"]["status"] == "no":
        issues.append(f"the part cannot be seen in your sheet: {answer['visible']['note']}".rstrip(": "))
    elif answer["visible"]["status"] == "unsure":
        unsure.append("the part is hard to find in your sheet")
    for item in answer["details"]:
        if item["status"] == "no":
            issues.append(f"detail not visible in your sheet: {item['detail']}")
        elif item["status"] == "unsure":
            unsure.append(f"detail unclear in your sheet: {item['detail']}")
    return {"accept": not issues, "issues": issues, "unsure": unsure, "details": answer["details"]}


def blueprint(state: State) -> dict[str, Any]:
    sheet = dict(state.get("sheet") or {})
    comp = state["component"]
    if sheet.get("skipped"):
        return {"sheet": {**sheet, "verdict": {"accept": True, "issues": [], "unsure": [], "details": []}}}
    details = _details(comp)
    if sheet.get("given"):
        answer = agent_step.ask_json(
            "blueprint_given",
            GIVEN_PROMPT.format(label=comp.get("label") or comp["id"], description=comp.get("description") or "",
                                details="; ".join(f'"{d}"' for d in details)),
            files={"sheet.png": Path(sheet["path"])}, check=check_given(details), cli=state.get("cli"),
            fresh_reviewer=True,
        )
        return {"sheet": {**sheet, "verdict": verdict_of_given(answer)}}
    files = {"sheet.png": Path(sheet["path"])}
    if state.get("conceptPath"):
        files["concept.png"] = Path(state["conceptPath"])
    if sheet.get("cropPath"):
        files["crop.png"] = Path(sheet["cropPath"])
    answer = agent_step.ask_json(
        "blueprint",
        BLUEPRINT_PROMPT.format(label=comp.get("label") or comp["id"], description=comp.get("description") or "",
                                details="; ".join(f'"{d}"' for d in details)),
        files=files, check=check_blueprint(details), cli=state.get("cli"), fresh_reviewer=True,
    )
    return {"sheet": {**sheet, "verdict": verdict_of(answer)}}


def sheet_of(state: State) -> dict[str, Any]:
    return state.get("sheet") or {}


def _review(state: State, title: str) -> InterruptRequest:
    item = _sheet_item(state)
    return {
        "kind": "gallery_review", "title": title,
        "summary": tr("{label} 的四视图", label=item["label"]), "items": [item], "assetId": None, "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("合格"), "style": "primary"},
            {"action": "revise", "label": tr("打回重画"), "style": "secondary", "requiresNote": False},
        ],
        "data": {"componentId": item["id"],
                 "referenceUrl": reference_ref(sheet_of(state).get("cropPath") or state.get("conceptPath"))},
    }


def review_blueprint(state: State) -> InterruptRequest:
    return _review(state, tr("请审核这一件的四视图"))


def judge_blueprint(state: State) -> ResumeDecision:
    """Unattended: the checks and the checklist decide; a failed sheet is redrawn, at most `maxRework` times."""
    sheet = state.get("sheet") or {}
    ok = (sheet.get("check") or {}).get("ok", True) and (sheet.get("verdict") or {}).get("accept", True)
    if sheet.get("given") or ok or int(state.get("round") or 0) > max_rework():
        return {"action": "approve"}
    issues = [*(sheet.get("check") or {}).get("reasons", []), *(sheet.get("verdict") or {}).get("issues", [])]
    return {"action": "revise", "note": "; ".join(issues)}


def apply_blueprint(state: State, decision: ResumeDecision) -> dict[str, Any] | None:
    update = _revise(state, decision)
    if update is not None:
        return update
    ctx: Any = gates.context()
    sheet, comp = state.get("sheet") or {}, state.get("component") or {}
    chosen = ((decision.get("itemDecisions") or {}).get(comp.get("id", "")) or {}).get("backend")
    leftover = [*(sheet.get("check") or {}).get("reasons", []), *(sheet.get("verdict") or {}).get("issues", []),
                *(sheet.get("verdict") or {}).get("unsure", [])]
    for text in leftover:
        ctx.doubt({
            "componentId": comp.get("id", ""), "anchor": None, "tried": int(state.get("round") or 0), "tool": "",
            "nodeId": "blueprint", "what": tr("{label} 的四视图：{what}，请过目", label=comp.get("label") or "", what=text),
        })
    verified = bool((sheet.get("check") or {}).get("ok") and (sheet.get("verdict") or {}).get("accept"))
    update: dict[str, Any] = {"sheet": {**sheet, "approved": True, "verified": verified}}
    if chosen in dict(BACKENDS):
        update["component"] = {**comp, "backend": chosen, "backendChoice": {"by": "user", "reason": ""}}
    return update


def route_blueprint(state: State) -> str | None:
    sheet = state.get("sheet") or {}
    return "draw" if sheet.get("feedback") and not sheet.get("given") else None


# ---------------------------------------------------------------- the child graph's entry and output


def enter_sheet(state: State) -> str:
    """A given sheet is only checked; otherwise the part is drawn first."""
    return "sheetcheck" if (state.get("sheet") or {}).get("path") else "draw"


def sheet_output(state: State) -> dict[str, Any]:
    sheet = state.get("sheet") or {}
    comp = state.get("component") or {}
    return {"sheet": sheet, "cropPath": sheet.get("cropPath"), "backend": comp.get("backend"),
            "backendChoice": comp.get("backendChoice")}


# ---------------------------------------------------------------- hidden node of the main graph


def accepted(sheet: dict[str, Any] | None) -> bool:
    if not sheet or not (sheet.get("skipped") or sheet.get("path")):
        return False
    return bool(sheet.get("approved") or (sheet.get("verdict") or {}).get("accept", False))


def pending_sheets(state: State) -> list[str]:
    """Components that still need a drawing: no sheet yet, or one that was rejected."""
    sheets = state.get("sheets") or {}
    return [cid for cid in state.get("order") or [] if not accepted(sheets.get(cid))]


def sheet_children(state: State) -> list[ChildSpec]:
    components = state.get("components") or {}
    given = (
        {"path": state["sheetPath"], "given": True}
        if state.get("inputKind") == "sheet" and state.get("sheetPath") else {}
    )
    return [
        {
            "graph": "sheet", "key": cid, "title": components[cid].get("label") or cid,
            "input": {"component": components[cid], "conceptPath": state.get("conceptPath"),
                      "prompt": state.get("prompt") or "", "sheet": given, "round": 0, "cli": state.get("cli")},
        }
        for cid in pending_sheets(state)
    ]


def wait_sheets(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    if state.get("modulePlan") and state.get("inputKind") == "concept" and not state.get("sheetPath"):
        # The worker receives the original plus its blockout; these are context
        # crops, never passed off as generated or independently approved views.
        references, updates = {}, {}
        folder, concept = ctx.new_dir(), Path(state["conceptPath"])
        for i, cid in enumerate(state["order"]):
            box = _crop_box(state["components"][cid])
            path = None
            if box:
                dest = folder / str(i)
                dest.mkdir(exist_ok=True)
                path = str(crop_part(concept, box, dest))
            updates[cid] = {"cropPath": path}
            references[cid] = {"skipped": True, "direct": True, "cropPath": path, "source": "module_context"}
        ctx.log(f"Prepared {len(references)} member references from the source image and spatial plan")
        return {"redraw": [], "sheets": references, "components": updates}
    specs = sheet_children(state)
    if not specs:
        return {"redraw": []}
    sheets: dict[str, Any] = {}
    comps: dict[str, Any] = {}
    for result in gates.wait_children(specs):
        cid = result["key"]
        output = result.get("output") or {}
        if result.get("status") == "completed" and output.get("sheet"):
            sheets[cid] = output["sheet"]
            comps[cid] = {k: output[k] for k in ("cropPath", "backend", "backendChoice") if output.get(k)}
            continue
        box = _crop_box(state["components"][cid])
        concept = state.get("conceptPath")
        crop = crop_part(Path(concept), box, ctx.new_dir()) if box and concept and Path(concept).is_file() else None
        comps[cid] = {"cropPath": str(crop) if crop else None}
        sheets[cid] = {"skipped": True, "cropPath": comps[cid]["cropPath"],
                       "verdict": {"accept": True, "issues": [], "unsure": [], "details": []}}
        ctx.doubt({
            "componentId": cid, "anchor": None, "tried": 0, "tool": "", "nodeId": "wait_sheets",
            "what": tr("这一件的四视图没有画成，直接参照概念图建模"),
        })
    return {"sheets": sheets, "components": comps, "redraw": []}
