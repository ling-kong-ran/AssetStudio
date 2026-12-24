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

from . import ai_keys, concept_guide, damaged_files, media, picture_request, projects, shared_files, turnaround_draw
from .i18n import tr
from .local_reconstruction import local_file
from .store import Problem, Store

DRAFT_ID_RE = re.compile(r"^cd_[0-9a-f]{16}$")
CANDIDATE_ID_RE = re.compile(r"^c[1-9][0-9]{0,2}$")
DEFAULT_CANDIDATES = 1
MAX_CANDIDATES_PER_ROUND = 4
MAX_TOTAL_CANDIDATES = 16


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


def _unanswered(reason: str) -> str:
    return tr("画概念图的请求没有收到结果：{reason}。图可能已经画出并计费，重试后再画一次会再次计费。", reason=reason)


def _undecided(state: dict[str, Any]) -> bool:
    """A request has no known outcome, and the person was told: another one is up to them."""
    return bool((state.get("asked") or {}).get("reason"))


def _settled(store: Store, folder: Path, state: dict[str, Any]) -> dict[str, Any]:
    """The draft, for whoever holds its folder. One that still says it is being drawn was cut off: it says so and waits
    for the person, like one whose picture was refused."""
    if state["state"] != "generating":
        return state
    asked, reason = state.get("asked"), picture_request.interrupted()
    if lost := picture_request.undecided(store, asked):
        state["asked"] = {**asked, "reason": lost}
    for row in state["candidates"]:
        row["check"] = row["check"] or concept_guide.check(folder / row["file"], use_vision=False)
    state.update(state="waiting", updatedAt=time.time(), drawError=_failed(reason) if state.get("toDraw", 1) else "")
    _save(folder, state)
    return state


def _load(store: Store, folder: Path) -> dict[str, Any]:
    state = _read(folder)
    held = shared_files.lease(folder) if state["state"] == "generating" else None
    if held is None:
        return state
    with closing(held):
        return _settled(store, folder, _read(folder))


@contextmanager
def _working(store: Store, folder: Path):
    """The draft, for whoever changes it. Nobody else does meanwhile, least of all while a picture is being paid for."""
    _read(folder)
    held = shared_files.lease(folder)
    if held is None:
        raise Problem(409, tr("正在生成概念图，请等它完成"))
    with closing(held):
        yield _settled(store, folder, _read(folder))


def _as_png(source: Path, dest: Path) -> None:
    with Image.open(source) as im:
        im.load()
        if im.format != "PNG":
            im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(dest, format="PNG")
        elif source != dest:
            shutil.copyfile(source, dest)


def _channel_configured(store: Store) -> dict[str, Any] | None:
    cfg = ai_keys.get_active_image_config(store)
    if not isinstance(cfg, dict):
        return None
    if cfg.get("protocol") not in ("mcp_image","google_flow") and not cfg.get("apiKey"):
        return None
    return cfg


def _generate_via_channel(store: Store, prompt: str) -> dict[str, Any] | None:
    """Generate one picture via the user's configured image channel; never names a specific server or local model."""
    return media.configured_image(store, prompt, []) if _channel_configured(store) else None


def _checked(store: Store, picture: Path, drawn: dict[str, Any]) -> dict[str, Any]:
    """The advisory check of a picture the channel drew, with a finding when it came out smaller than asked for."""
    found = concept_guide.check(picture, store=store)
    if not drawn.get("warning"):
        return found
    smaller = concept_guide._finding("requested_size", "warning", drawn["warning"], fixable=False)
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
        "maxCandidatesPerRound": MAX_CANDIDATES_PER_ROUND,
        "selectedCandidateId": state.get("selectedCandidateId"),
        "approvedCandidateId": state.get("approvedCandidateId"),
        "singleAssetJobId": state.get("singleAssetJobId"),
        "sourceJobId": state.get("sourceJobId"),
        "declineNote": state.get("declineNote") or "",
        "prompt": state.get("prompt") or "",
        "candidates": cands_out,
        "rounds": list(state.get("rounds") or []),
        # Why a picture is missing: the channel's reason, and whether another try may be charged again.
        "drawError": _unanswered(state["asked"]["reason"]) if _undecided(state) else state.get("drawError") or "",
        "lostPicture": state["asked"]["task"] if _undecided(state) else None,
        "channelAvailable": turnaround_draw.available(store),
        # Modelling starts with drawings of the approved picture: said before the approval, not after it.
        "viewsWarning": turnaround_draw.missing(store) if state["state"] != "approved" else None,
    }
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
    return _project_for_ui(store, _load(store, _folder(store, draft_id)), include_paths=include_paths)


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
                state = _load(store, jf.parent)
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
        proj = _project_for_ui(store, row, include_paths=False)
        if "projectId" in row:
            proj["projectId"] = row["projectId"]
        out.append(proj)
    return out


def _candidate(state: dict[str, Any], source: str, model: dict[str, Any], late: dict[str, Any] | None = None) -> dict[str, Any]:
    """A new candidate of the current round. `late`: the earlier request it answers, with the words of its own round."""
    ident = _next_candidate_id(state)
    entry, prompt = (state["rounds"][late["entry"]], late["text"]) if late else (state["rounds"][-1], state["prompt"])
    return {"id": ident, "file": f"{ident}.png", "source": source, "round": entry["round"], "createdAt": time.time(),
            "prompt": prompt, "model": model.get("model") or None, "channelName": model.get("channelName") or None, "check": None}


def _add(state: dict[str, Any], candidate: dict[str, Any], late: dict[str, Any] | None = None) -> None:
    state["candidates"].append(candidate)
    state["rounds"][late["entry"] if late else -1]["candidateIds"].append(candidate["id"])
    state.update(selectedCandidateId=candidate["id"], channelMessage=None, updatedAt=time.time())
    if not late:
        state["declineNote"] = ""


def _need_room(state: dict[str, Any], round_num: int, count: int) -> None:
    if len(_round_candidates(state, round_num)) + count > MAX_CANDIDATES_PER_ROUND:
        raise Problem(409, tr("这一轮最多保留 {max} 张候选图，可以先确认或说明哪里不对。", max=MAX_CANDIDATES_PER_ROUND), code="CANDIDATE_LIMIT")
    if len(state["candidates"]) + count > MAX_TOTAL_CANDIDATES:
        raise Problem(409, tr("草稿候选图数量已达上限，请新建草稿"), code="CANDIDATE_LIMIT")


def _begin(store: Store, folder: Path, state: dict[str, Any], *, action: str, note: str, count: int) -> None:
    """Room for `count` more pictures and what they show. A declined draft goes on in its next round."""
    round_num = _current_round(state) + (state["state"] == "declined")
    _need_room(state, round_num, count)
    wanted = {"project_brief": concept_guide.active_project_brief(store), "notes": note or state["declineNote"] or state["notes"]}
    if state["sourceImage"]:
        seen = concept_guide.check(folder / state["sourceImage"], store=store, use_vision=False)
        state["prompt"] = concept_guide.build_redraw_prompt(description=state["description"], findings=seen.get("findings"), **wanted)
    else:
        state["prompt"] = concept_guide.build_concept_prompt(state["description"], **wanted)
    state["rounds"].append({"round": round_num, "at": time.time(), "action": action, "note": note, "candidateIds": []})


def _draw(store: Store, folder: Path, state: dict[str, Any], channel: dict[str, Any], count: int) -> None:
    """`count` candidates from the image channel, each kept as it arrives. Without a picture the draft waits for the person
    and says why; a request whose outcome is unknown is never repeated by itself. A picture that Flow still has for other
    words is paid for: it is fetched first and kept with the round that asked for it, and does not answer this one."""
    refs = [folder / state["sourceImage"]] if state["sourceImage"] else []
    project = projects.owner(store, "concept_draft", state["id"])

    def record(asked: dict[str, Any] | None, _drawn: bool) -> None:
        state.update(asked=asked and {"entry": len(state["rounds"]) - 1, **asked}, updatedAt=time.time())
        _save(folder, state)

    state.update(state="generating", drawError="", toDraw=count)
    try:
        while state["toDraw"]:
            asked = state.get("asked")
            late = asked if asked and asked["text"] != state["prompt"] and picture_request.standing(store, asked) == "open" else None
            row = _candidate(state, "image_channel", {}, late)
            picture = folder / row["file"]
            drawn = picture_request.draw(store, channel, state["prompt"], refs, picture, asked, record,
                                         project=project, failed=_failed, unanswered=_unanswered)
            try:
                _as_png(picture, picture)
            except (OSError, ValueError, SyntaxError) as exc:
                picture.unlink()
                raise Problem(502, _failed(tr("图像模型返回的图片不能用"))) from exc
            row.update(model=drawn.get("model") or None, channelName=drawn.get("channelName") or None)
            _add(state, row, late)
            if not late:
                state["toDraw"] -= 1
            _save(folder, state)
            row["check"] = _checked(store, picture, drawn)
            if late:
                _need_room(state, _current_round(state), state["toDraw"])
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
    if type(count) is not int or not 1 <= count <= MAX_CANDIDATES_PER_ROUND:
        raise Problem(
            422,
            tr("每次最多生成 {max} 张候选图（默认 1 张）", max=MAX_CANDIDATES_PER_ROUND),
            code="INVALID_CANDIDATE_COUNT",
        )
    if images is not None and (not isinstance(images, list) or len(images) > MAX_CANDIDATES_PER_ROUND):
        raise Problem(
            422,
            tr("单次最多提交 {max} 张候选图", max=MAX_CANDIDATES_PER_ROUND),
            code="INVALID_CANDIDATE_COUNT",
        )
    pictures = [local_file(raw, image=True) for raw in images or []]
    given = {"description": str(description or "").strip()[:1000], "notes": str(notes or "").strip()[:1000],
             "assumption": str(assumption or "").strip()[:400]}
    if not draft_id and not given["description"] and not pictures and not redraw_from:
        raise Problem(422, tr("请先提供模型描述或参考图片"))
    channel = None if pictures else _channel_configured(store)
    folder = _folder(store, draft_id) if draft_id else _create(store, redraw_from=redraw_from, source_job_id=source_job_id, turn_id=turn_id)

    with _working(store, folder) as state:
        if state["state"] == "approved":
            raise Problem(409, tr("该概念图草稿已确认并开始建模，请新建草稿"))
        state.update({key: value for key, value in given.items() if value})
        _begin(store, folder, state, note=given["notes"], count=len(pictures) or count,
               action="redraw" if state["sourceImage"] else "add_candidates" if draft_id else "propose")
        if pictures:
            for path in pictures:
                row = _candidate(state, "agent_tool", {})
                _as_png(path, folder / row["file"])
                row["check"] = concept_guide.check(folder / row["file"], store=store)
                _add(state, row)
            state["drawError"] = ""
            if _undecided(state):
                state["asked"] = None  # there is a picture now, so nobody has to decide about the lost one
        elif channel is None:
            state["channelMessage"] = tr("当前未配置生图渠道。请由 Agent 用自带的生图工具按提示词出图并附给草稿，或请用户直接上传概念图。")
        else:
            _draw(store, folder, state, channel, count)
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
    with _working(store, folder) as state:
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

        resolved_usage = str(usage if usage is not None else (state.get("description") or "")).strip()[:500]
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


def decline(store: Store, draft_id: str, *, note: str) -> dict[str, Any]:
    """User declines the current candidates with feedback; draft stays open for the agent's next round."""
    folder = _folder(store, draft_id)
    with _working(store, folder) as state:
        if state["state"] == "approved":
            raise Problem(409, tr("已确认开始建模的草稿不能再退回"))
        clean_note = str(note or "").strip()[:1000]
        if not clean_note:
            raise Problem(422, tr("请写明哪里不对，方便 Agent 重画"))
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


def another(store: Store, draft_id: str, *, notes: str | None = None, lost: str | None = None) -> dict[str, Any]:
    """User asks for one more candidate in the current round (capped at 4 per round). `lost` is the `lostPicture` their screen
    tells them about: they agree to pay for another one."""
    channel = _channel_configured(store)
    if channel is None:
        raise Problem(
            422,
            tr("未配置生图渠道，无法直接再来一张。请在「AI 渠道」配置生图接口，或让 Agent 重新出图。"),
            code="IMAGE_GEN_NOT_CONFIGURED",
        )
    folder = _folder(store, draft_id)
    with _working(store, folder) as state:
        if state["state"] == "approved":
            raise Problem(409, tr("已确认开始建模的草稿不能再追加候选图"))
        _begin(store, folder, state, action="another", note=str(notes or "").strip()[:1000] or state["notes"], count=1)
        if _undecided(state) and state["asked"]["task"] == lost:
            state["asked"] = None
        _draw(store, folder, state, channel, 1)
        return _project_for_ui(store, state, include_paths=False)
