"""Concept drafts: agent proposes concept images, the user approves by eye before modelling starts."""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image

from . import ai_keys, concept_guide, damaged_files, media, projects, turnaround_draw
from .i18n import tr
from .local_reconstruction import local_file
from .store import Problem, Store

DRAFT_ID_RE = re.compile(r"^cd_[0-9a-f]{16}$")
CANDIDATE_ID_RE = re.compile(r"^c[1-9][0-9]{0,2}$")
DEFAULT_CANDIDATES = 1
MAX_CANDIDATES_PER_ROUND = 4
MAX_TOTAL_CANDIDATES = 16
VALID_SOURCES = ("image_channel", "agent_tool", "user_upload")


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


def _save_image_file(dest: Path, *, src_path: Path | None = None, raw_bytes: bytes | None = None) -> None:
    if raw_bytes is not None:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            if im.format == "PNG":
                dest.write_bytes(raw_bytes)
            else:
                im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(dest, format="PNG")
        return
    if src_path is not None:
        with Image.open(src_path) as im:
            im.load()
            if im.format == "PNG":
                shutil.copyfile(src_path, dest)
            else:
                im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(dest, format="PNG")
        return
    raise Problem(422, tr("缺少概念图文件"))


def _decode_base64_image(raw: str) -> bytes:
    text = str(raw or "").strip()
    if not text:
        raise Problem(422, tr("请先上传概念图"))
    if "," in text and text.lower().startswith("data:"):
        text = text.split(",", 1)[1].strip()
    try:
        data = base64.b64decode(text, validate=False)
    except Exception as exc:
        raise Problem(422, tr("概念图数据格式无效")) from exc
    if not data or len(data) > 25 * 1024 * 1024:
        raise Problem(422, tr("概念图体积超出限制"))
    return data


def _channel_configured(store: Store) -> dict[str, Any] | None:
    cfg = ai_keys.get_active_image_config(store)
    if not isinstance(cfg, dict):
        return None
    if cfg.get("protocol") not in ("mcp_image","google_flow") and not cfg.get("apiKey"):
        return None
    return cfg


def _generate_via_channel(
    store: Store,
    prompt: str,
    *,
    reference_path: Path | None = None,
) -> dict[str, Any] | None:
    """Generate one picture via the user's configured image channel; never names a specific server or local model."""
    cfg = _channel_configured(store)
    if cfg is None:
        return None
    refs = [reference_path] if reference_path is not None else []
    return media.configured_image(store, prompt, refs)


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
    folder = _folder(store, draft_id)
    state = _read(folder)
    return _project_for_ui(store, state, include_paths=include_paths)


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
    source: str | None = None,
    turn_id: str | None = None,
) -> dict[str, Any]:
    """Create a concept draft or add candidates to an existing open draft. Never approves."""
    if type(count) is not int or not 1 <= count <= MAX_CANDIDATES_PER_ROUND:
        raise Problem(
            422,
            tr("每次最多生成 {max} 张候选图（默认 1 张）", max=MAX_CANDIDATES_PER_ROUND),
            code="INVALID_CANDIDATE_COUNT",
        )
    if images is not None:
        if not isinstance(images, list) or len(images) > MAX_CANDIDATES_PER_ROUND:
            raise Problem(
                422,
                tr("单次最多提交 {max} 张候选图", max=MAX_CANDIDATES_PER_ROUND),
                code="INVALID_CANDIDATE_COUNT",
            )
    clean_desc = str(description or "").strip()[:1000]
    clean_notes = str(notes or "").strip()[:1000]
    clean_assumption = str(assumption or "").strip()[:400]
    now = time.time()

    if draft_id:
        folder = _folder(store, draft_id)
        state = _read(folder)
        if state["state"] == "approved":
            raise Problem(409, tr("该概念图草稿已确认并开始建模，请新建草稿"))
        if clean_desc:
            state["description"] = clean_desc
        if clean_notes:
            state["notes"] = clean_notes
        if clean_assumption:
            state["assumption"] = clean_assumption
        cur_round = _current_round(state)
        if state["state"] == "declined":
            cur_round += 1
        existing_in_round = len(_round_candidates(state, cur_round))
    else:
        if not clean_desc and not images and not redraw_from:
            raise Problem(422, tr("请先提供模型描述或参考图片"))
        ident = "cd_" + uuid4().hex[:16]
        folder = _folder(store, ident)
        folder.mkdir(parents=True, exist_ok=True)
        cur_round = 1
        existing_in_round = 0
        state = {
            "id": ident,
            "description": clean_desc,
            "assumption": clean_assumption,
            "notes": clean_notes,
            "state": "generating",
            "createdAt": now,
            "updatedAt": now,
            "sourceImage": None,
            "sourceJobId": source_job_id,
            "candidates": [],
            "selectedCandidateId": None,
            "approvedCandidateId": None,
            "singleAssetJobId": None,
            "declineNote": "",
            "prompt": "",
            "rounds": [],
            **({"turnId": str(turn_id).strip()} if str(turn_id or "").strip() else {}),
        }
        if redraw_from:
            ref_path = local_file(redraw_from, image=True)
            _save_image_file(folder / "source.png", src_path=ref_path)
            state["sourceImage"] = "source.png"
        _save(folder, state)
        projects.record_item(store, "concept_draft", ident)

    ref_file = (folder / state["sourceImage"]) if state.get("sourceImage") else None
    brief = concept_guide.active_project_brief(store)
    effective_notes = clean_notes or state.get("declineNote") or state.get("notes") or ""
    if ref_file and ref_file.is_file():
        ref_check = concept_guide.check(ref_file, store=store, use_vision=False)
        prompt = concept_guide.build_redraw_prompt(
            description=state["description"],
            project_brief=brief,
            notes=effective_notes,
            findings=ref_check.get("findings"),
        )
    else:
        prompt = concept_guide.build_concept_prompt(
            state["description"],
            project_brief=brief,
            notes=effective_notes,
        )
    state["prompt"] = prompt

    added_ids: list[str] = []
    channel_msg: str | None = None

    if images:
        if existing_in_round + len(images) > MAX_CANDIDATES_PER_ROUND:
            raise Problem(
                409,
                tr("这一轮最多保留 {max} 张候选图", max=MAX_CANDIDATES_PER_ROUND),
                code="CANDIDATE_LIMIT",
            )
        if len(state["candidates"]) + len(images) > MAX_TOTAL_CANDIDATES:
            raise Problem(409, tr("草稿候选图数量已达上限，请新建草稿"), code="CANDIDATE_LIMIT")
        cand_source = source if source in VALID_SOURCES else "agent_tool"
        for raw_img in images:
            src_path = local_file(raw_img, image=True)
            cid = _next_candidate_id(state)
            fname = f"{cid}.png"
            dest = folder / fname
            _save_image_file(dest, src_path=src_path)
            checked = concept_guide.check(dest, store=store)
            state["candidates"].append(
                {
                    "id": cid,
                    "file": fname,
                    "source": cand_source,
                    "round": cur_round,
                    "createdAt": time.time(),
                    "prompt": prompt,
                    "model": None,
                    "channelName": None,
                    "check": checked,
                }
            )
            added_ids.append(cid)
    else:
        if existing_in_round + count > MAX_CANDIDATES_PER_ROUND:
            raise Problem(
                409,
                tr("这一轮最多生成 {max} 张候选图", max=MAX_CANDIDATES_PER_ROUND),
                code="CANDIDATE_LIMIT",
            )
        if len(state["candidates"]) + count > MAX_TOTAL_CANDIDATES:
            raise Problem(409, tr("草稿候选图数量已达上限，请新建草稿"), code="CANDIDATE_LIMIT")
        cfg = _channel_configured(store)
        if cfg is None:
            channel_msg = tr("当前未配置生图渠道。请由 Agent 用自带的生图工具按提示词出图并附给草稿，或请用户直接上传概念图。")
        else:
            state["state"] = "generating"
            state["updatedAt"] = time.time()
            _save(folder, state)
            for _ in range(count):
                gen = _generate_via_channel(store, prompt, reference_path=ref_file)
                if gen is None:
                    channel_msg = tr("当前未配置生图渠道。请由 Agent 用自带的生图工具按提示词出图并附给草稿，或请用户直接上传概念图。")
                    break
                cid = _next_candidate_id(state)
                fname = f"{cid}.png"
                dest = folder / fname
                _save_image_file(dest, raw_bytes=gen["imageBytes"])
                checked = _checked(store, dest, gen)
                state["candidates"].append(
                    {
                        "id": cid,
                        "file": fname,
                        "source": "image_channel",
                        "round": cur_round,
                        "createdAt": time.time(),
                        "prompt": prompt,
                        "model": gen.get("model") or None,
                        "channelName": gen.get("channelName") or None,
                        "check": checked,
                    }
                )
                added_ids.append(cid)

    if added_ids:
        state["selectedCandidateId"] = added_ids[-1]
        state["declineNote"] = ""
        state["channelMessage"] = None
    elif channel_msg:
        state["channelMessage"] = channel_msg

    state["state"] = "waiting"
    state["updatedAt"] = time.time()
    state["rounds"].append(
        {
            "round": cur_round,
            "at": state["updatedAt"],
            "action": "redraw" if ref_file else ("add_candidates" if draft_id else "propose"),
            "note": clean_notes,
            "candidateIds": added_ids,
        }
    )
    _save(folder, state)
    return _project_for_ui(store, state, include_paths=True)


def redraw_from_upload(
    store: Store,
    *,
    image_base64: str | None = None,
    source_job_id: str | None = None,
    description: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Create a concept draft by redrawing an uploaded picture or an existing single-asset concept."""
    cfg = _channel_configured(store)
    if cfg is None:
        raise Problem(
            422,
            tr("未配置生图渠道，无法重画概念图。请在「AI 渠道」配置生图接口，或让 Agent 用自带生图工具重画。"),
            code="IMAGE_GEN_NOT_CONFIGURED",
        )
    ident = "cd_" + uuid4().hex[:16]
    folder = _folder(store, ident)
    folder.mkdir(parents=True, exist_ok=True)
    src_dest = folder / "source.png"

    clean_desc = str(description or "").strip()[:1000]
    if source_job_id:
        from . import single_asset

        sa_root = single_asset._folder(store, source_job_id)
        single_asset._read(sa_root)
        _save_image_file(src_dest, src_path=sa_root / "concept.png")
    elif image_base64:
        raw = _decode_base64_image(image_base64)
        _save_image_file(src_dest, raw_bytes=raw)
    else:
        shutil.rmtree(folder, ignore_errors=True)
        raise Problem(422, tr("请先提供需要重画的原图"))

    now = time.time()
    src_check = concept_guide.check(src_dest, store=store, use_vision=False)
    brief = concept_guide.active_project_brief(store)
    prompt = concept_guide.build_redraw_prompt(
        description=clean_desc,
        project_brief=brief,
        notes=notes,
        findings=src_check.get("findings"),
    )
    state: dict[str, Any] = {
        "id": ident,
        "description": clean_desc,
        "assumption": "",
        "notes": str(notes or "").strip()[:1000],
        "state": "generating",
        "createdAt": now,
        "updatedAt": now,
        "sourceImage": "source.png",
        "sourceJobId": source_job_id,
        "candidates": [],
        "selectedCandidateId": None,
        "approvedCandidateId": None,
        "singleAssetJobId": None,
        "declineNote": "",
        "prompt": prompt,
        "rounds": [],
    }
    _save(folder, state)
    projects.record_item(store, "concept_draft", ident)

    gen = _generate_via_channel(store, prompt, reference_path=src_dest)
    if gen is None:
        raise Problem(
            422,
            tr("未配置生图渠道，无法重画概念图。"),
            code="IMAGE_GEN_NOT_CONFIGURED",
        )
    cid = "c1"
    fname = f"{cid}.png"
    dest = folder / fname
    _save_image_file(dest, raw_bytes=gen["imageBytes"])
    checked = _checked(store, dest, gen)
    state["candidates"].append(
        {
            "id": cid,
            "file": fname,
            "source": "image_channel",
            "round": 1,
            "createdAt": time.time(),
            "prompt": prompt,
            "model": gen.get("model") or None,
            "channelName": gen.get("channelName") or None,
            "check": checked,
        }
    )
    state["selectedCandidateId"] = cid
    state["state"] = "waiting"
    state["updatedAt"] = time.time()
    state["rounds"].append(
        {
            "round": 1,
            "at": state["updatedAt"],
            "action": "redraw",
            "note": state["notes"],
            "candidateIds": [cid],
        }
    )
    _save(folder, state)
    return _project_for_ui(store, state, include_paths=False)


def check_upload(store: Store, *, image_base64: str) -> dict[str, Any]:
    """Run advisory checks on an uploaded base64 image without persisting a draft."""
    raw = _decode_base64_image(image_base64)
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        return concept_guide.check(im, store=store, use_vision=False)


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
    state = _read(folder)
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
    state = _read(folder)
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


def another(store: Store, draft_id: str, *, notes: str | None = None) -> dict[str, Any]:
    """User asks for one more candidate in the current round (capped at 4 per round)."""
    folder = _folder(store, draft_id)
    state = _read(folder)
    if state["state"] == "approved":
        raise Problem(409, tr("已确认开始建模的草稿不能再追加候选图"))
    cur_round = _current_round(state)
    if state["state"] == "declined":
        cur_round += 1
    if len(_round_candidates(state, cur_round)) >= MAX_CANDIDATES_PER_ROUND:
        raise Problem(
            409,
            tr("这一轮最多保留 {max} 张候选图，可以先确认或说明哪里不对。", max=MAX_CANDIDATES_PER_ROUND),
            code="CANDIDATE_LIMIT",
        )
    if len(state.get("candidates") or []) >= MAX_TOTAL_CANDIDATES:
        raise Problem(409, tr("草稿候选图数量已达上限，请新建草稿"), code="CANDIDATE_LIMIT")
    cfg = _channel_configured(store)
    if cfg is None:
        raise Problem(
            422,
            tr("未配置生图渠道，无法直接再来一张。请在「AI 渠道」配置生图接口，或让 Agent 重新出图。"),
            code="IMAGE_GEN_NOT_CONFIGURED",
        )

    extra_notes = str(notes or "").strip()[:1000] or state.get("notes") or ""
    ref_file = (folder / state["sourceImage"]) if state.get("sourceImage") else None
    brief = concept_guide.active_project_brief(store)
    if ref_file and ref_file.is_file():
        prompt = concept_guide.build_redraw_prompt(
            description=state.get("description") or "",
            project_brief=brief,
            notes=extra_notes,
        )
    else:
        prompt = concept_guide.build_concept_prompt(
            state.get("description") or "",
            project_brief=brief,
            notes=extra_notes,
        )
    state["prompt"] = prompt
    state["state"] = "generating"
    state["updatedAt"] = time.time()
    _save(folder, state)

    gen = _generate_via_channel(store, prompt, reference_path=ref_file)
    if gen is None:
        state["state"] = "waiting"
        _save(folder, state)
        raise Problem(422, tr("未配置生图渠道，无法直接再来一张。"), code="IMAGE_GEN_NOT_CONFIGURED")

    cid = _next_candidate_id(state)
    fname = f"{cid}.png"
    dest = folder / fname
    _save_image_file(dest, raw_bytes=gen["imageBytes"])
    checked = _checked(store, dest, gen)
    now = time.time()
    state["candidates"].append(
        {
            "id": cid,
            "file": fname,
            "source": "image_channel",
            "round": cur_round,
            "createdAt": now,
            "prompt": prompt,
            "model": gen.get("model") or None,
            "channelName": gen.get("channelName") or None,
            "check": checked,
        }
    )
    state["selectedCandidateId"] = cid
    state["declineNote"] = ""
    state["channelMessage"] = None
    state["state"] = "waiting"
    state["updatedAt"] = now
    state["rounds"].append(
        {
            "round": cur_round,
            "at": now,
            "action": "another",
            "note": extra_notes,
            "candidateIds": [cid],
        }
    )
    _save(folder, state)
    return _project_for_ui(store, state, include_paths=False)
