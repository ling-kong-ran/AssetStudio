"""Concept drafts: agent proposes concept images, the user approves by eye before modelling starts."""

from __future__ import annotations

import json
import re
import shutil
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image

from . import ai, concept_guide, damaged_files, projects, shared_files, turnaround_draw
from .i18n import tr
from .local_reconstruction import local_file
from .store import Problem, Store
from .workflow.pictures import drawer

DRAFT_ID_RE = re.compile(r"^cd_[0-9a-f]{16}$")
CANDIDATE_ID_RE = re.compile(r"^c[1-9][0-9]{0,2}$")
DEFAULT_CANDIDATES = 1


def _root(store: Store) -> Path:
    return store.root / "concept_drafts"


def _folder(store: Store, draft_id: str) -> Path:
    if not isinstance(draft_id, str) or not DRAFT_ID_RE.fullmatch(draft_id):
        raise Problem(422, tr("无效的概念图草稿编号"))
    return _root(store) / draft_id


def _save(folder: Path, state: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / ("draft-" + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(folder / "draft.json")


def _read(folder: Path) -> dict[str, Any]:
    path = folder / "draft.json"
    if not path.is_file():
        raise Problem(404, tr("找不到指定的概念图草稿"))
    return json.loads(path.read_text(encoding="utf-8"))


def _failed(reason: str) -> str:
    return tr("概念图没有画出来：{reason}", reason=reason)


def _settled(folder: Path, state: dict[str, Any]) -> dict[str, Any]:
    """The draft, for whoever holds its folder. One that still says it is being drawn was cut off: it says so and waits
    for the person, like one whose picture was refused."""
    if state["state"] != "generating":
        return state
    for row in state["candidates"]:
        row["check"] = row["check"] or concept_guide.check(folder / row["file"], use_vision=False)
    state.update(state="waiting", updatedAt=time.time(), drawError=_failed(tr("任务已中断")) if state.get("toDraw", 1) else "")
    _save(folder, state)
    return state


def _load(folder: Path) -> dict[str, Any]:
    state = _read(folder)
    held = shared_files.lease(folder) if state["state"] == "generating" else None
    if held is None:
        return state
    with closing(held):
        return _settled(folder, _read(folder))


@contextmanager
def _working(folder: Path):
    """The draft, for whoever changes it. Nobody else does meanwhile."""
    _read(folder)
    held = shared_files.lease(folder)
    if held is None:
        raise Problem(409, tr("正在生成概念图，请等它完成"))
    with closing(held):
        yield _settled(folder, _read(folder))


def _as_png(source: Path, dest: Path) -> None:
    with Image.open(source) as im:
        im.load()
        if im.format != "PNG":
            im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(dest, format="PNG")
        elif source != dest:
            shutil.copyfile(source, dest)


def _a_channel_draws(store: Store) -> bool:
    """Without an image channel no program is asked here: the agent that proposes the draft draws it itself, or the person brings it."""
    by = drawer(ai.here(store))
    return by is not None and by.kind == "channel"


def _checked(store: Store, picture: Path, warning: str | None) -> dict[str, Any]:
    """The advisory check of a picture the channel drew, with a finding when it came out smaller than asked for."""
    found = concept_guide.check(picture, store=store)
    if not warning:
        return found
    smaller = concept_guide._finding("requested_size", "warning", warning, fixable=False)
    return {**found, "ok": False, "findings": [smaller, *found["findings"]]}


def _current_round(state: dict[str, Any]) -> int:
    rounds = state.get("rounds") or []
    return max((int(r.get("round") or 1) for r in rounds), default=1)


def _round_candidates(state: dict[str, Any], round_num: int) -> list[dict[str, Any]]:
    return [c for c in (state.get("candidates") or []) if int(c.get("round") or 1) == round_num]


def _next_candidate_id(state: dict[str, Any]) -> str:
    used = {str(c.get("id") or "") for c in (state.get("candidates") or [])}
    idx = len(used) + 1
    while f"c{idx}" in used:
        idx += 1
    return f"c{idx}"


def _short_name(description: str) -> str:
    clean = re.sub(r"\s+", " ", str(description or "").strip())
    return (clean[:48] if clean else "Concept")


def _project_for_ui(store: Store, state: dict[str, Any], *, include_paths: bool = False) -> dict[str, Any]:
    folder = _folder(store, state["id"])
    cur_round = _current_round(state)
    cands_out = []
    for c in state.get("candidates") or []:
        entry: dict[str, Any] = {
            "id": c["id"],
            "source": c["source"],
            "round": int(c.get("round") or 1),
            "createdAt": c.get("createdAt"),
            "model": c.get("model"),
            "channelName": c.get("channelName"),
            "check": concept_guide.localize_check(c.get("check")),
            "imageUrl": f"/concept-drafts/{state['id']}/candidates/{c['id']}/image",
        }
        if include_paths:
            entry["path"] = str(folder / c["file"])
        cands_out.append(entry)

    by = ai.who(ai.here(store)).draws
    out: dict[str, Any] = {
        "id": state["id"],
        "description": state.get("description") or "",
        "assumption": state.get("assumption") or "",
        "notes": state.get("notes") or "",
        "state": state["state"],
        "createdAt": state["createdAt"],
        "updatedAt": state["updatedAt"],
        "currentRound": cur_round,
        "roundCandidateCount": len(_round_candidates(state, cur_round)),
        "selectedCandidateId": state.get("selectedCandidateId"),
        "approvedCandidateId": state.get("approvedCandidateId"),
        "singleAssetJobId": state.get("singleAssetJobId"),
        "sourceJobId": state.get("sourceJobId"),
        "declineNote": state.get("declineNote") or "",
        "prompt": state.get("prompt") or "",
        "candidates": cands_out,
        "rounds": list(state.get("rounds") or []),
        "drawError": state.get("drawError") or "",  # why a picture is missing
        "channelAvailable": by is not None and by.kind == "channel",
        # Modelling starts with drawings of the approved picture: said before the approval, not after it.
        "viewsWarning": turnaround_draw.missing(store) if state["state"] != "approved" else None,
    }
    if include_paths:
        out["references"] = [str(path) for path in _references(folder, state)]
    if state.get("channelMessage"):
        out["channelMessage"] = state["channelMessage"]
    if state.get("turnId"):
        out["turnId"] = state["turnId"]
    return out


def candidate_image_path(store: Store, draft_id: str, candidate_id: str) -> tuple[Path, str]:
    if not isinstance(candidate_id, str) or not CANDIDATE_ID_RE.fullmatch(candidate_id):
        raise Problem(422, tr("无效的候选图编号"))
    folder = _folder(store, draft_id)
    state = _read(folder)
    for c in state.get("candidates") or []:
        if c.get("id") == candidate_id:
            target = (folder / str(c.get("file") or "")).resolve()
            if folder.resolve() not in target.parents or not target.is_file():
                raise Problem(404, tr("候选图片文件不存在"))
            return target, "image/png"
    raise Problem(404, tr("找不到指定的候选图"))


def get_draft(store: Store, draft_id: str, *, include_paths: bool = False) -> dict[str, Any]:
    return _project_for_ui(store, _load(_folder(store, draft_id)), include_paths=include_paths)


def list_drafts(store: Store, *, limit: int = 20, project: str | None = None) -> list[dict[str, Any]]:
    base = _root(store)
    if not base.is_dir():
        return []
    raw_rows: list[dict[str, Any]] = []
    for jf in base.glob("cd_*/draft.json"):
        try:
            state = json.loads(jf.read_text(encoding="utf-8"))
            if not isinstance(state, dict) or state.get("id") != jf.parent.name:
                raise ValueError(tr("概念草图记录 {name} 格式无效", name=jf.parent.name))
            if state.get("state") == "generating":
                state = _load(jf.parent)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            damaged_files.skipped(store, jf, exc)
            continue
        raw_rows.append(state)
    raw_rows.sort(key=lambda r: float(r.get("updatedAt") or r.get("createdAt") or 0), reverse=True)
    filtered = projects.filter_items(store, "concept_draft", raw_rows, id_key="id", project=project)
    out = []
    for row in filtered[: max(1, min(int(limit), 50))]:
        try:
            proj = _project_for_ui(store, row, include_paths=False)
        except (KeyError, TypeError) as exc:  # not a record this version writes
            damaged_files.skipped(store, _folder(store, row["id"]) / "draft.json", exc)
            continue
        if "projectId" in row:
            proj["projectId"] = row["projectId"]
        out.append(proj)
    return out


def _candidate(state: dict[str, Any], source: str, by: Any = None) -> dict[str, Any]:
    """A new candidate of the current round. `by`: who drew it, when AssetStudio had it drawn."""
    ident = _next_candidate_id(state)
    return {"id": ident, "file": f"{ident}.png", "source": source, "round": state["rounds"][-1]["round"], "createdAt": time.time(),
            "prompt": state["prompt"], "model": by and by.model, "channelName": by and by.label, "check": None}


def _add(state: dict[str, Any], candidate: dict[str, Any]) -> None:
    state["candidates"].append(candidate)
    state["rounds"][-1]["candidateIds"].append(candidate["id"])
    state.update(selectedCandidateId=candidate["id"], channelMessage=None, declineNote="", updatedAt=time.time())


def _next_round(state: dict[str, Any]) -> int:
    """A declined draft goes on in its next round."""
    return _current_round(state) + (state["state"] == "declined")


def _select(state: dict[str, Any], candidate_id: str | None) -> None:
    """The person speaks about the candidate they are looking at."""
    if candidate_id is None:
        return
    if all(c["id"] != candidate_id for c in state["candidates"]):
        raise Problem(422, tr("找不到选中的候选图"))
    state["selectedCandidateId"] = candidate_id


def _references(folder: Path, state: dict[str, Any]) -> list[Path]:
    """What whoever draws the next picture has to see: the person's own picture, and the candidate that the person looked at last."""
    seen = [c["file"] for c in state["candidates"] if c["id"] == state["selectedCandidateId"]]
    return [folder / name for name in (state["sourceImage"], *seen) if name]


def _begin(store: Store, folder: Path, state: dict[str, Any], *, action: str, note: str) -> None:
    """What the pictures of this turn show."""
    round_num = _next_round(state)
    wanted = {"project_brief": concept_guide.active_project_brief(store), "notes": note or state["declineNote"] or state["notes"]}
    if state["sourceImage"]:
        seen = concept_guide.check(folder / state["sourceImage"], store=store, use_vision=False)
        state["prompt"] = concept_guide.build_redraw_prompt(description=state["description"], findings=seen.get("findings"), **wanted)
    else:
        state["prompt"] = concept_guide.build_concept_prompt(state["description"], **wanted)
    if state["selectedCandidateId"]:
        state["prompt"] += concept_guide.about_the_last_draft(with_source=bool(state["sourceImage"]), criticised=bool(note or state["declineNote"]))
    state["rounds"].append({"round": round_num, "at": time.time(), "action": action, "note": note, "candidateIds": []})


def _draw(store: Store, folder: Path, state: dict[str, Any], count: int) -> None:
    """`count` candidates from the image channel, each kept as it arrives. Without a picture the draft waits for the person
    and says why."""
    refs = _references(folder, state)
    state.update(state="generating", drawError="", toDraw=count, updatedAt=time.time())
    _save(folder, state)
    try:
        while state["toDraw"]:
            try:
                drawn = ai.draw(ai.here(store), state["prompt"], task=f"{state['id']}:{_next_candidate_id(state)}", references=refs)
            except Problem as exc:
                raise Problem(exc.status, _failed(str(exc)), code=exc.code, extra=exc.extra) from exc
            row = _candidate(state, "image_channel", drawn.by)
            picture = folder / row["file"]
            shutil.copyfile(drawn.path, picture)
            _add(state, row)
            state["toDraw"] -= 1
            _save(folder, state)
            row["check"] = _checked(store, picture, drawn.warning)
    except Exception as exc:
        state["drawError"] = str(exc) or type(exc).__name__
        if isinstance(exc, Problem):
            raise Problem(exc.status, str(exc), code=exc.code, extra={**exc.extra, "draftId": state["id"]}) from exc
        raise
    finally:
        state.update(state="waiting", updatedAt=time.time())
        _save(folder, state)


def _create(store: Store, *, redraw_from: str | None, source_job_id: str | None, turn_id: str | None) -> Path:
    ident, now = "cd_" + uuid4().hex[:16], time.time()
    source = local_file(redraw_from, image=True) if redraw_from else None
    folder = _folder(store, ident)
    folder.mkdir(parents=True, exist_ok=True)
    if source:
        _as_png(source, folder / "source.png")
    _save(folder, {
        "id": ident,
        "description": "",
        "assumption": "",
        "notes": "",
        "state": "waiting",
        "createdAt": now,
        "updatedAt": now,
        "sourceImage": "source.png" if source else None,
        "sourceJobId": source_job_id,
        "candidates": [],
        "selectedCandidateId": None,
        "approvedCandidateId": None,
        "singleAssetJobId": None,
        "declineNote": "",
        "prompt": "",
        "rounds": [],
        **({"turnId": str(turn_id).strip()} if str(turn_id or "").strip() else {}),
    })
    projects.record_item(store, "concept_draft", ident)
    return folder


def propose(
    store: Store,
    *,
    description: str = "",
    notes: str = "",
    assumption: str = "",
    images: list[str] | None = None,
    count: int = DEFAULT_CANDIDATES,
    draft_id: str | None = None,
    redraw_from: str | None = None,
    source_job_id: str | None = None,
    turn_id: str | None = None,
) -> dict[str, Any]:
    """Create a concept draft or add candidates to an existing open draft. Never approves."""
    if type(count) is not int or count < 1:
        raise Problem(422, tr("候选图的数量要写成不小于 1 的整数"), code="INVALID_CANDIDATE_COUNT")
    if images is not None and not isinstance(images, list):
        raise Problem(422, tr("候选图要写成一组图片路径"), code="INVALID_CANDIDATE_COUNT")
    pictures = [local_file(raw, image=True) for raw in images or []]
    given = {"description": str(description or "").strip(), "notes": str(notes or "").strip(), "assumption": str(assumption or "").strip()}
    if not draft_id and not given["description"] and not pictures and not redraw_from:
        raise Problem(422, tr("请先提供模型描述或参考图片"))
    a_channel_draws = not pictures and _a_channel_draws(store)
    folder = _folder(store, draft_id) if draft_id else _create(store, redraw_from=redraw_from, source_job_id=source_job_id, turn_id=turn_id)

    with _working(folder) as state:
        if state["state"] == "approved":
            raise Problem(409, tr("该概念图草稿已确认并开始建模，请新建草稿"))
        state.update({key: value for key, value in given.items() if value})
        _begin(store, folder, state, note=given["notes"],
               action="redraw" if state["sourceImage"] else "add_candidates" if draft_id else "propose")
        if pictures:
            for path in pictures:
                row = _candidate(state, "agent_tool")
                _as_png(path, folder / row["file"])
                row["check"] = concept_guide.check(folder / row["file"], store=store)
                _add(state, row)
            state["drawError"] = ""
        elif not a_channel_draws:
            state["channelMessage"] = tr("当前未配置生图渠道。请由 Agent 用自带的生图工具按提示词出图并附给草稿，或请用户直接上传概念图。")
        else:
            _draw(store, folder, state, count)
        state.update(state="waiting", updatedAt=time.time())
        _save(folder, state)
        return _project_for_ui(store, state, include_paths=True)


# ---------------------------------------------------------------------------
# User-only actions (desktop UI routes ONLY; never exposed as MCP actions)
# ---------------------------------------------------------------------------

def approve(
    store: Store,
    draft_id: str,
    *,
    candidate_id: str | None = None,
    quality: str = "balanced",
    engine: str = "all",
    articulated: bool = False,
    usage: str | None = None,
) -> dict[str, Any]:
    """User approves a candidate by eye and starts the linked single-asset job."""
    from . import single_asset

    folder = _folder(store, draft_id)
    with _working(folder) as state:
        if state["state"] == "approved":
            raise Problem(409, tr("该概念图草稿已经确认过了"))
        candidates = state.get("candidates") or []
        if not candidates:
            raise Problem(409, tr("还没有可供确认的候选图"))
        target_id = candidate_id or state.get("selectedCandidateId") or candidates[-1]["id"]
        chosen = next((c for c in candidates if c["id"] == target_id), None)
        if chosen is None:
            raise Problem(422, tr("找不到选中的候选图"))
        cand_path = folder / chosen["file"]
        if not cand_path.is_file():
            raise Problem(404, tr("候选图片文件不存在"))

        resolved_usage = str(usage if usage is not None else (state.get("description") or "")).strip()
        create_params: dict[str, Any] = {
            "reference": str(cand_path),
            "quality": quality,
            "engine": engine,
            "articulated": articulated,
        }
        if resolved_usage:
            create_params["usage"] = resolved_usage
        job = single_asset.create(
            store,
            create_params,
            name=_short_name(state.get("description") or ""),
            turn_id=state.get("turnId"),
            draft_id=state["id"],
        )
        now = time.time()
        state["state"] = "approved"
        state["approvedCandidateId"] = chosen["id"]
        state["selectedCandidateId"] = chosen["id"]
        state["singleAssetJobId"] = job["id"]
        state["updatedAt"] = now
        state["rounds"].append(
            {
                "round": _current_round(state),
                "at": now,
                "action": "approve",
                "note": chosen["id"],
                "candidateIds": [chosen["id"]],
            }
        )
        _save(folder, state)
        return {
            "draft": _project_for_ui(store, state, include_paths=False),
            "job": job,
        }


def decline(store: Store, draft_id: str, *, note: str, candidate_id: str | None = None) -> dict[str, Any]:
    """User declines the current candidates with feedback; draft stays open for the agent's next round. `candidate_id`: the one the
    feedback is about, else the one selected so far."""
    folder = _folder(store, draft_id)
    with _working(folder) as state:
        if state["state"] == "approved":
            raise Problem(409, tr("已确认开始建模的草稿不能再退回"))
        clean_note = str(note or "").strip()
        if not clean_note:
            raise Problem(422, tr("请写明哪里不对，方便 Agent 重画"))
        _select(state, candidate_id)
        now = time.time()
        state["state"] = "declined"
        state["declineNote"] = clean_note
        state["notes"] = clean_note
        state["updatedAt"] = now
        state["rounds"].append(
            {
                "round": _current_round(state),
                "at": now,
                "action": "decline",
                "note": clean_note,
                "candidateIds": [],
            }
        )
        _save(folder, state)
        return _project_for_ui(store, state, include_paths=False)


def another(store: Store, draft_id: str, *, notes: str | None = None, candidate_id: str | None = None) -> dict[str, Any]:
    """User asks for one more candidate in the current round. `candidate_id`: the one they look at, else the one selected so far."""
    if not _a_channel_draws(store):
        raise Problem(
            422,
            tr("未配置生图渠道，无法直接再来一张。请在「AI 渠道」配置生图接口，或让 Agent 重新出图。"),
            code="IMAGE_GEN_NOT_CONFIGURED",
        )
    folder = _folder(store, draft_id)
    with _working(folder) as state:
        if state["state"] == "approved":
            raise Problem(409, tr("已确认开始建模的草稿不能再追加候选图"))
        _select(state, candidate_id)
        _begin(store, folder, state, action="another", note=str(notes or "").strip())
        _draw(store, folder, state, 1)
        return _project_for_ui(store, state, include_paths=False)
