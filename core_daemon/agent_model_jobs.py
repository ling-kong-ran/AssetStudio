"""Background agent-driven 3D modeling jobs and local CLI launcher (M4).

Replaces template-based generation: the product validates a 4-view reference sheet, creates a
tracked task under `<data_dir>/agent_model_jobs/<id>/job.json`, and launches the user's already
signed-in agent CLI (`claude` or `codex`) connected to AssetStudio's local Streamable HTTP MCP.
Only one launched modeling job executes at a time; additional requests queue cleanly.
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from . import agent_cli, damaged_files, projects
from .agent_cli import (
    BUILTIN_CLI_IDS,
    BUILTIN_CLI_SPECS,
    DEFAULT_TIMEOUT_MINUTES,
    VALID_CLIS,
    get_cli_settings,
    save_cli_settings,
)
from .i18n import current_locale, tr, use_locale
from .store import Problem, Store

_RUN_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_ACTIVE_PROCS: dict[str, subprocess.Popen] = {}
_LIVE: set[str] = set()
_CANCELLED: set[str] = set()

_JOB_ID_RE = re.compile(r"am_[a-f0-9]{12}")
_SINGLE_JOB_ID_RE = re.compile(r"sa_[a-f0-9]{20}")
_MEDIA_RE = re.compile(r"[A-Za-z0-9._-]{3,96}\.(png|jpg|jpeg|webp)")
_SINGLE_CHECK_MEDIA_RE = re.compile(r"v(\d+)__check\.jpg")

STAGES = (
    "queued",
    "preparing",
    "launching",
    "modeling",
    "delivering",
    "completed",
    "failed",
    "cancelled",
)
ACTIVE_STAGES = ("queued", "preparing", "launching", "modeling", "delivering")
MAX_ROUNDS = 10
PASS_ISO_MIN = 90.0
# Inactivity threshold for unlinked external MCP modeling jobs (no active lock / worker).
# Decoupled from `timeoutMinutes` (which is the 60–240 min total wall-clock cap for a live CLI turn).
MCP_IDLE_TIMEOUT_SECONDS = 600


# ---------------------------------------------------------------------------
# Paths, settings, and persistence helpers
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _skills_dir() -> Path:
    return _repo_root() / ".agents" / "skills" / "assetstudio-modeling"


def _budgets_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "game_budgets.json"


def _jobs_root(store: Store) -> Path:
    root = store.root / "agent_model_jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _job_dir(store: Store, job_id: str) -> Path:
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        raise Problem(400, tr("无效的建模任务编号"))
    return _jobs_root(store) / job_id


def _media_url(job_id: str, filename: str) -> str:
    return f"/production/agent-model/media/{job_id}/{filename}"


def _write(store: Store, job: dict[str, Any]) -> dict[str, Any]:
    job["updatedAt"] = round(time.time(), 3)
    d = _job_dir(store, job["id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "job.json.tmp"
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(d / "job.json")
    return job


def _read_raw(store: Store, job_id: str) -> dict[str, Any] | None:
    p = _job_dir(store, job_id) / "job.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _owning_turn_finished(store: Store, turn_id: Any) -> bool:
    """Return True when a job's owning local Agent CLI turn is no longer running."""
    tid = str(turn_id or "").strip()
    if not tid:
        return False
    snap = agent_cli.get_live_turn(tid, store=store)
    if snap is None:
        return True
    return str(snap.get("status") or "") != "running"


def _is_single_asset_lock_live(folder: Path) -> bool:
    """True when `single_asset._editing` holds an active lock owned by a live process."""
    lock = folder / "active"
    try:
        raw_pid = lock.read_text("ascii").strip()
    except FileNotFoundError:
        return False
    pid = int(raw_pid)
    from .component_sheets import _owner_exited

    return not _owner_exited(pid)


def _is_component_set_generating(store: Store, set_id: Any) -> bool:
    sid = str(set_id or "").strip()
    if not sid:
        return False
    from .component_sheets import _owner_exited, load_set

    try:
        data = load_set(store, sid)
    except Problem as exc:
        if exc.status == 404:
            return False
        raise
    return data.get("stage") == "generating" and not _owner_exited(data.get("ownerPid"))


def _reconcile(store: Store, job: dict[str, Any]) -> dict[str, Any]:
    with _STATE_LOCK:
        # UI-launched tasks lose their worker thread on server restart.
        if job.get("source") == "ui" and job.get("stage") in ACTIVE_STAGES and job.get("id") not in _LIVE:
            job["stage"] = "failed"
            if (_job_dir(store, job["id"]) / "parallel_state.json").is_file():
                job["canResumeParallel"] = True
                job["error"] = job.get("error") or tr("服务重启，并行任务已暂停，可续跑未完成组件")
            else:
                job["error"] = job.get("error") or tr("服务重启，任务已中断，请重新发起")
            job["message"] = tr("任务已中断")
            _write(store, job)
        elif job.get("source") == "agent" and job.get("stage") in ACTIVE_STAGES:
            if _is_component_set_generating(store, job.get("componentSetId")):
                return job
            turn_id = job.get("turnId")
            if turn_id:
                if _owning_turn_finished(store, turn_id):
                    job["stage"] = "failed"
                    job["error"] = job.get("error") or tr("外部 MCP 会话超时未更新，任务已中断")
                    job["message"] = tr("任务已中断")
                    _write(store, job)
            else:
                last_ts = float(job.get("updatedAt") or job.get("createdAt") or 0)
                if last_ts > 0 and (time.time() - last_ts) > MCP_IDLE_TIMEOUT_SECONDS:
                    job["stage"] = "failed"
                    job["error"] = job.get("error") or tr("外部 MCP 会话超时未更新，任务已中断")
                    job["message"] = tr("任务已中断")
                    _write(store, job)
    return job


def _single_image_reference_check() -> dict[str, Any]:
    return {
        "available": False,
        "verdict": "single_image",
        "geometryCeiling": None,
        "summary": None,
    }


def _decorate_job(job: dict[str, Any], store: Store | None = None) -> dict[str, Any]:
    out = dict(job)
    jid = out["id"]
    inp = dict(out.get("input") or {})
    ref_file = inp.get("referenceFile")
    if ref_file:
        inp["referenceUrl"] = _media_url(jid, str(ref_file))
    out["input"] = inp
    if inp.get("kind") != "sheet":
        ref_chk = out.get("referenceCheck")
        if isinstance(ref_chk, dict) and ref_chk.get("available"):
            out["referenceCheck"] = _single_image_reference_check()
    if store is not None and _JOB_ID_RE.fullmatch(jid):
        jdir = _jobs_root(store) / jid
        out["hasLog"] = (jdir / "agent.log").is_file()
        from .component_parallel import load_parallel_state

        pstate = load_parallel_state(jdir)
        if pstate is not None:
            out["parallel"] = {
                "mode": pstate.get("mode"),
                "stage": pstate.get("stage"),
                "concurrency": pstate.get("concurrency"),
                "runningCount": pstate.get("runningCount", 0),
                "decision": pstate.get("decision"),
                "order": pstate.get("order") or [],
                "components": pstate.get("components") or {},
                "assembly": pstate.get("assembly"),
            }
            if not out.get("parallelDecision") and pstate.get("decision"):
                out["parallelDecision"] = pstate["decision"]
    else:
        out["hasLog"] = bool((out.get("agent") or {}).get("log"))
    rounds_out = []
    for r in out.get("rounds") or []:
        rd = dict(r)
        renders = dict(rd.get("renders") or {})
        rd["renderUrls"] = {
            k: _media_url(jid, Path(str(v)).name)
            for k, v in renders.items()
            if v and _MEDIA_RE.fullmatch(Path(str(v)).name)
        }
        rounds_out.append(rd)
    out["rounds"] = rounds_out
    return out


def _single_assets_root(store: Store) -> Path:
    return store.exports / "single_assets"


def _decorate_single_asset_job(store: Store, folder: Path, raw: dict[str, Any]) -> dict[str, Any]:
    jid = str(raw.get("id") or folder.name)
    created = float(raw.get("createdAt") or folder.stat().st_mtime)
    revs = list(raw.get("revisions") or [])
    stage_raw = str(raw.get("stage") or "planning")
    if stage_raw == "completed":
        stage = "completed"
        progress = 100
    elif stage_raw in ("failed", "cancelled"):
        stage = stage_raw
        progress = min(90, 20 + 25 * len(revs))
    else:
        if _is_single_asset_lock_live(folder):
            stage = "modeling"
        elif raw.get("turnId"):
            stage = "failed" if _owning_turn_finished(store, raw.get("turnId")) else "modeling"
        else:
            mtime = float((folder / "job.json").stat().st_mtime) if (folder / "job.json").is_file() else created
            stage = "failed" if (time.time() - mtime) > MCP_IDLE_TIMEOUT_SECONDS else "modeling"
        progress = min(90, 20 + 25 * len(revs))

    rounds_out: list[dict[str, Any]] = []
    best_mean = 0.0
    best_worst = 0.0
    best_ready = False
    best_round = 0
    for r in revs:
        rev_no = int(r.get("revision") or len(rounds_out) + 1)
        chk = r.get("check") or {}
        ta = chk.get("turnaround") or {}
        views_map = ta.get("views") or {}
        mean_m = float(ta.get("meanMatch") or 0.0)
        worst_m = min((float(v.get("match") or 0.0) for v in views_map.values() if isinstance(v, dict)), default=0.0)
        ready = bool(ta.get("ready"))
        if ready or mean_m >= best_mean:
            best_mean = mean_m
            best_worst = worst_m
            best_ready = ready
            best_round = rev_no
        render_urls: dict[str, str] = {}
        if (folder / f"v{rev_no}" / "check.jpg").is_file():
            render_urls["check"] = _media_url(jid, f"v{rev_no}__check.jpg")
        if rev_no == len(revs) and (folder / "views" / "rulers.png").is_file():
            render_urls["rulers"] = _media_url(jid, "views__rulers.png")
        parts_txt = " / ".join(
            f"{k}:{float(v.get('match') or 0):.1f}%"
            for k, v in views_map.items()
            if isinstance(v, dict) and v.get("match") is not None
        )
        tris = chk.get("triangles")
        note_bits = [b for b in (parts_txt, f"{tris} tris" if tris else "") if b]
        rounds_out.append({
            "round": rev_no,
            "renderUrls": render_urls,
            "note": " · ".join(note_bits),
        })

    delivery = raw.get("delivery") or {}
    asset_id = (delivery.get("asset") or {}).get("id")
    if not asset_id and revs:
        asset_id = revs[-1].get("sourceAsset")
    lods = list(delivery.get("lods") or [])
    deliverables: dict[str, Any] = {}
    if delivery.get("path"):
        deliverables["files"] = [
            {
                "format": "glb",
                "engine": str(raw.get("engine") or "all"),
                "path": str(delivery.get("path")),
                "lod0Triangles": lods[0].get("triangles") if lods else None,
                "lodCount": len(lods) if lods else None,
                "passed": True,
            }
        ]
    if stage == "completed":
        msg = (
            tr("单图建模已交付（四向均分 {mean}）", mean=f"{best_mean:.1f}")
            if best_mean > 0
            else tr("单图建模已交付")
        )
    elif stage == "failed":
        msg = tr("任务已中断")
    else:
        msg = tr("单图建模进行中（第 {n} 轮）", n=len(revs)) if revs else tr("单图建模准备中")

    return {
        "id": jid,
        "name": str(raw.get("name") or jid),
        "createdAt": created,
        "updatedAt": float((folder / "job.json").stat().st_mtime) if (folder / "job.json").is_file() else created,
        "source": "agent",
        "singleAssetWorkflow": True,
        "componentWorkflow": False,
        "hasLog": False,
        "input": {
            "kind": "image",
            "prompt": "",
            "referenceFile": "concept.png",
            "referenceUrl": _media_url(jid, "concept.png") if (folder / "concept.png").is_file() else None,
        },
        "stage": stage,
        "progress": progress,
        "message": msg,
        "agent": {"cli": "mcp", "pid": 0, "log": "", "startedAt": created},
        "referenceCheck": _single_image_reference_check(),
        "rounds": rounds_out,
        "best": {
            "round": best_round,
            "heldOut": False,
            "isoOverall": round(best_mean, 1),
            "orthoGeometry": round(best_worst, 1),
            "passed": best_ready or stage == "completed",
        },
        "assetId": asset_id,
        "deliverables": deliverables,
        "error": tr("外部 MCP 会话超时未更新，任务已中断") if stage == "failed" else None,
    }


def get_job(store: Store, job_id: str) -> dict[str, Any]:
    if _SINGLE_JOB_ID_RE.fullmatch(job_id or ""):
        folder = _single_assets_root(store) / job_id
        jf = folder / "job.json"
        if not jf.is_file():
            raise Problem(404, tr("未找到该建模任务"))
        return _decorate_single_asset_job(store, folder, json.loads(jf.read_text(encoding="utf-8")))
    raw = _read_raw(store, job_id)
    if raw is None:
        raise Problem(404, tr("未找到该建模任务"))
    return _decorate_job(_reconcile(store, raw), store)


def list_jobs(store: Store, limit: int = 30) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for d in _jobs_root(store).iterdir():
        f = d / "job.json"
        if d.is_dir() and _JOB_ID_RE.fullmatch(d.name) and f.is_file():
            raw_job = damaged_files.read(store, f)
            if raw_job is None:
                continue
            jobs.append(_decorate_job(_reconcile(store, raw_job), store))
    sa_root = _single_assets_root(store)
    if sa_root.is_dir():
        for d in sa_root.iterdir():
            f = d / "job.json"
            if d.is_dir() and _SINGLE_JOB_ID_RE.fullmatch(d.name) and f.is_file():
                raw_sa = damaged_files.read(store, f)
                if raw_sa is None:
                    continue
                jobs.append(_decorate_single_asset_job(store, d, raw_sa))
    jobs.sort(key=lambda j: float(j.get("createdAt") or 0), reverse=True)
    return jobs[: max(1, int(limit))]


def get_media_path(store: Store, job_id: str, filename: str) -> Path:
    if not _MEDIA_RE.fullmatch(filename or ""):
        raise Problem(400, tr("无效的媒体文件路径"))
    if _SINGLE_JOB_ID_RE.fullmatch(job_id or ""):
        base = (_single_assets_root(store) / job_id).resolve()
        if filename == "concept.png":
            target = (base / "concept.png").resolve()
        elif filename == "views__rulers.png":
            target = (base / "views" / "rulers.png").resolve()
        else:
            m = _SINGLE_CHECK_MEDIA_RE.fullmatch(filename)
            if not m:
                raise Problem(404, tr("图片尚未生成或不存在"))
            target = (base / f"v{m.group(1)}" / "check.jpg").resolve()
        if base not in target.parents or not target.is_file():
            raise Problem(404, tr("图片尚未生成或不存在"))
        return target
    base = _job_dir(store, job_id).resolve()
    target = (base / filename).resolve()
    if base not in target.parents or not target.is_file():
        raise Problem(404, tr("图片尚未生成或不存在"))
    return target


def read_job_log(store: Store, job_id: str, tail_lines: int = 200) -> dict[str, Any]:
    d = _job_dir(store, job_id)
    if not (d / "job.json").is_file():
        raise Problem(404, tr("未找到该建模任务"))
    log_p = d / "agent.log"
    if not log_p.is_file():
        return {"jobId": job_id, "exists": False, "content": "", "lines": 0}
    text = log_p.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    cap = max(1, min(1000, int(tail_lines)))
    return {
        "jobId": job_id,
        "exists": True,
        "totalLines": len(lines),
        "lines": min(len(lines), cap),
        "content": "\n".join(lines[-cap:]),
    }


def _tail_log(log_path: Path, n: int = 40) -> str:
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError as exc:
        return f"[unable to read {log_path.name}: {exc}]"


# ---------------------------------------------------------------------------
# CLI discovery & capabilities
# ---------------------------------------------------------------------------

def _which_cli(name: str) -> str | None:
    return agent_cli._which_cli(name)


def _image_generation_info(store: Store) -> dict[str, Any]:
    from . import ai_keys

    if hasattr(ai_keys, "get_image_generation_info"):
        return dict(ai_keys.get_image_generation_info(store))
    if hasattr(ai_keys, "is_image_generation_configured"):
        return {"configured": bool(ai_keys.is_image_generation_configured(store))}
    return {"configured": False, "source": "none"}


def _image_generation_configured(store: Store) -> bool:
    return bool(_image_generation_info(store).get("configured"))


def capabilities(store: Store) -> dict[str, Any]:
    from .component_sheets import resolve_image_backend

    cli_caps = agent_cli.list_cli_capabilities(store, which_fn=_which_cli)
    image_error: str | None = None
    try:
        image_info = _image_generation_info(store)
    except Problem as exc:
        image_error = str(exc)
        image_info = {"configured": False, "source": "error", "reason": image_error}
    img_backend = None
    if image_error is None:
        try:
            img_backend = resolve_image_backend(store)
        except Problem as exc:
            # The selected image channel is gone or has no key. That says nothing about the agent itself.
            img_backend = None
            image_error = str(exc)
            image_info = {**image_info, "reason": image_error}
    return {
        **cli_caps,
        "componentImageAvailable": img_backend is not None,
        "componentImageModel": img_backend["model"] if img_backend else None,
        "componentImageProvider": img_backend["source"] if img_backend else None,
        "componentImageError": image_error,
        "imageGeneration": image_info,
    }


def resolve_cli(store: Store, requested: str | None = None) -> tuple[str, str]:
    """Return `(cli_name, executable_path)` or raise Problem(422, code='NO_AGENT_CLI')."""
    return agent_cli.resolve_cli(store, requested, which_fn=_which_cli)


# ---------------------------------------------------------------------------
# Reference image decoding & 4-view sheet detection
# ---------------------------------------------------------------------------

def _decode_image(image_base64: str) -> Image.Image:
    raw = image_base64.split(",", 1)[1] if image_base64.strip().startswith("data:") else image_base64
    try:
        data = base64.b64decode(raw, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise Problem(422, tr("参考图不是有效的 base64 图片")) from exc
    if len(data) > 25 * 1024 * 1024:
        raise Problem(413, tr("参考图超过 25 MB"))
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as exc:
        raise Problem(422, tr("无法读取参考图（支持 PNG / JPG / WebP）")) from exc
    if min(im.size) < 128:
        raise Problem(422, tr("参考图太小：至少需要 128 像素"))
    return im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")


def _classify_four_view_sheet(ref_path: Path) -> tuple[bool, dict[str, Any]]:
    """Determine whether `ref_path` is a valid 4-view sheet.

    Per spec: all 4 quadrants have foreground AND reference_check is not severely contradictory
    (geometryCeiling >= 70). Otherwise treat as a single image (NEEDS_SHEET).
    """
    from . import fidelity

    views = fidelity.load_reference_views(ref_path)
    quad_px = {k: int(views[k][1].sum()) for k in ("iso", "top", "side", "front") if k in views}
    if len(quad_px) < 4 or any(cnt < 16 for cnt in quad_px.values()):
        return False, {"available": False, "reason": tr("参考图未包含完整的四格前景视图"), "quadrantPixels": quad_px}
    chk = fidelity.reference_check(ref_path)
    if not chk.get("available"):
        return False, chk
    ceiling = float(chk.get("geometryCeiling") or 0.0)
    if ceiling < 70.0:
        return False, chk
    return True, chk


def _pass_criteria_for_check(ref_check: dict[str, Any] | None) -> dict[str, Any]:
    ceiling = float((ref_check or {}).get("geometryCeiling") or 100.0)
    ortho_min = round(min(90.0, max(0.0, ceiling - 2.0)), 2)
    return {
        "isoOverallMin": PASS_ISO_MIN,
        "orthoGeometryMin": ortho_min,
        "geometryCeiling": round(ceiling, 2),
        "maxRounds": MAX_ROUNDS,
    }


def _iso_held_out_scored(fid: dict[str, Any]) -> bool:
    """True only when the iso view was scored with a fitted camera AND was never used to build the model."""
    iso = (fid.get("perView") or {}).get("iso")
    if not (bool(fid.get("isoScored")) and isinstance(iso, dict)):
        return False
    if iso.get("role") == "construction" or "iso" in (fid.get("constructionViews") or []):
        return False
    return True


def _evaluate_best(rounds: list[dict[str, Any]], ref_check: dict[str, Any] | None) -> dict[str, Any]:
    crit = _pass_criteria_for_check(ref_check)
    best_round = 0
    best_iso = 0.0
    best_ortho = 0.0
    best_passed = False
    for r in rounds:
        fid = r.get("fidelity") if isinstance(r.get("fidelity"), dict) else {}
        iso_scored = bool(fid.get("isoScored")) and isinstance((fid.get("perView") or {}).get("iso"), dict)
        iso_ov = float(((fid.get("perView") or {}).get("iso") or {}).get("overall") or 0.0) if iso_scored else 0.0
        ortho_geo = float(fid.get("orthoGeometryScore") or 0.0)
        passed = bool(
            _iso_held_out_scored(fid) and iso_ov >= crit["isoOverallMin"] and ortho_geo >= crit["orthoGeometryMin"]
        )
        r_num = int(r.get("round") or 0)
        if best_round == 0 or (passed and not best_passed) or (passed == best_passed and iso_ov > best_iso + 1e-6) or (
            passed == best_passed and abs(iso_ov - best_iso) <= 1e-6 and ortho_geo > best_ortho
        ):
            best_round = r_num
            best_iso = round(iso_ov, 2)
            best_ortho = round(ortho_geo, 2)
            best_passed = passed
    return {
        "round": best_round,
        "isoOverall": best_iso,
        "orthoGeometry": best_ortho,
        "passed": best_passed,
    }


# ---------------------------------------------------------------------------
# Subprocess launcher & environment isolation (delegated to shared agent_cli)
# ---------------------------------------------------------------------------

def _build_isolated_agent_env(*, extra: dict[str, str] | None = None, cli_name: str | None = None) -> dict[str, str]:
    return agent_cli.build_isolated_env(extra=extra, cli_name=cli_name)


def _resolve_mcp_connection(store: Store, mcp_port: int | None = None) -> tuple[str, str]:
    return agent_cli.resolve_mcp_connection(store, mcp_port=mcp_port, scope="model_3d")


def _task_instruction(task_id: str) -> str:
    return (
        f'Using AssetStudio MCP, call model_3d(action="task_get", params={{"task_id": "{task_id}"}}) '
        f"to claim the job, follow the returned instructions to build the 3D asset, and call task_complete."
    )


def _build_cli_command(
    cli_name: str,
    cli_exe: str,
    instruction: str,
    job_dir: Path,
    mcp_url: str,
    mcp_token: str,
    *,
    custom_cli: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, str], Path | None]:
    # A job directory is <data>/agent_model_jobs/<id>; the tools show the agent files in <data>/exports.
    return agent_cli.build_mcp_command(
        cli_name, cli_exe, instruction, job_dir, mcp_url, mcp_token, custom_cli=custom_cli, scope="model_3d",
        read_dirs=[Path(job_dir).resolve().parent.parent / "exports"],
    )


def _terminate_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        # An agent CLI is usually a .cmd launcher: ending only that leaves the agent running, with the job's files open.
        from .planner import kill_process_tree

        kill_process_tree(proc)
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
            return
        except subprocess.TimeoutExpired:
            pass
    except Exception:
        pass
    try:
        proc.kill()
        proc.wait(timeout=3.0)
    except Exception:
        pass


def _single_instruction(store, job, directory):
    from .single_asset import create
    budget_cfg = job.get("input", {}).get("budget")
    create_params: dict[str, Any] = {
        "reference": str(directory / job["input"]["referenceFile"]),
        "quality": job["singleQuality"],
    }
    raw_prompt = str(job["input"].get("prompt") or "").strip()
    if raw_prompt:
        create_params["usage"] = raw_prompt
    if isinstance(budget_cfg, dict) and isinstance(budget_cfg.get("maxTriangles"), (int, float)):
        tris_cap = max(256, min(2_000_000, int(round(float(budget_cfg["maxTriangles"])))))
        create_params["triangle_budget"] = tris_cap
    data = create(store, create_params, job["name"])
    job["singleAssetId"] = data["id"]
    budget_line = _format_budget_line(budget_cfg if isinstance(budget_cfg, dict) else job.get("budget"))
    extra = f" {budget_line}" if budget_line else ""
    return (f'Claim the job via AssetStudio MCP model_3d(action="asset_status", job_id="{data["id"]}"). '
            'Inspect conceptPath and decide yourself how to complete missing/invalid views: '
            'if 1 concept image -> generate full 4-view turnaround; '
            'if 3-view sheet -> preserve the 3 views and generate only the missing view via params.images; '
            'if 4-view sheet fails consistency/layout checks -> regenerate a clean 4-view sheet. '
            'Use asset_views(generate=true) or any image tool/MCP you have. '
            'If neither AssetStudio nor you have an image generator, judge before modeling: '
            'call asset_views(params={"skip":true}) to model directly from conceptPath with procedural PBR if geometry/materials are viable without generated views, '
            'OR stop early and explain concisely what image capability or reference views are needed so you do not waste quota. '
            'Follow conceptPath on any conflict. Do not call task_complete for this job.'
            + extra)


def _single_result(store, job):
    from .single_asset import run
    state = run(store, "asset_status", job["singleAssetId"], {})
    if state["stage"] != "completed":
        if stuck := state.get("jointsOnlyRevisions"):
            job.update(stage="failed", message=tr("活动部件的关节检查未通过，没有交付"),
                       error=tr("第 {revision} 版只差关节：部件在声明范围内会撞到别的部件，或要求可动的任务没有声明活动关节。可以在单图进度面板里查看姿态图，确认后按无碰撞范围交付。", revision=stuck[-1]))
            _write(store, job)
            return True
        rows = [r["check"]["turnaround"] for r in state["revisions"] if "ready" in r["check"].get("turnaround", {})
                and r["revision"] not in state["staleRevisions"]]
        if not rows or any(r["ready"] for r in rows):
            return False
        match, view = max(min((r["views"][v]["match"], v) for v in r["trustedViews"]) for r in rows)
        name = {"front": tr("正视"), "side": tr("右视"), "back": tr("背视"), "top": tr("顶视")}[view]
        job.update(stage="failed", message=tr("模型未达到交付标准，没有交付"),
                   error=tr("最接近的一版{name}图重合率 {match}%，交付要求每个可信视图不低于 90%。各版模型保留在单图进度面板里，可以打开查看，也可以在那里确认按某一版交付。", name=name, match=match))
        _write(store, job)
        return True
    delivery = state["delivery"]
    job.update(stage="completed", progress=100, assetId=delivery["asset"]["id"], error=None,
               message=tr("单图模型已交付。原图回投用于自检，遮挡面为推断。"),
               best={"heldOut": False, "passed": False, "round": state["selectedRevision"]},
               deliverables={k: delivery[k] for k in ("path", "bundlePath", "engineBundlePath")})
    _write(store, job)
    return True


def refresh_single(store, single_id):
    """A single-concept job the user accepted in the panel completes the task that launched it."""
    for folder in _jobs_root(store).iterdir():
        if not folder.is_dir() or not _JOB_ID_RE.fullmatch(folder.name):
            continue
        try:
            job = _read_raw(store, folder.name)
        except (OSError, ValueError, Problem) as exc:
            damaged_files.skipped(store, folder / "job.json", exc)
            continue
        if job and job.get("singleAssetId") == single_id and job.get("stage") == "failed":
            _single_result(store, job)


def launch(
    store: Store,
    job_id: str,
    *,
    cli_name: str,
    cli_exe: str,
    mcp_port: int | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run the external agent CLI for `job_id` under the serial `_RUN_LOCK`."""
    eff_timeout = float(
        timeout_s
        if timeout_s is not None
        else float(os.getenv("ASSET_STUDIO_AGENT_TIMEOUT_S") or (get_cli_settings(store)["timeoutMinutes"] * 60))
    )
    eff_timeout = max(5.0, eff_timeout)

    with _RUN_LOCK:
        try:
            with _STATE_LOCK:
                if job_id in _CANCELLED:
                    raw = _read_raw(store, job_id)
                    return raw or {"id": job_id, "stage": "cancelled"}
            job = _read_raw(store, job_id)
            if job is None:
                return {"id": job_id, "stage": "cancelled"}

            jd = _job_dir(store, job_id)
            log_path = jd / "agent.log"
            mcp_url, mcp_token = _resolve_mcp_connection(store, mcp_port=mcp_port)
            instruction = _task_instruction(job_id)

            temp_cfg: Path | None = None
            proc: subprocess.Popen | None = None
            timed_out = False
            try:
                agent_cli.require_cli_allowed(store, cli_name)
                if job.get("singleQuality"):
                    instruction = _single_instruction(store, job, jd)
                instruction = "\n".join([instruction, *projects.agent_lines(store)])
                if cli_name == "custom":
                    cmd, extra_env, temp_cfg = _build_cli_command(
                        cli_name, cli_exe, instruction, jd, mcp_url, mcp_token, custom_cli=get_cli_settings(store)
                    )
                else:
                    cmd, extra_env, temp_cfg = _build_cli_command(cli_name, cli_exe, instruction, jd, mcp_url, mcp_token)
                env = _build_isolated_agent_env(extra=extra_env, cli_name=cli_name)

                job["stage"] = "launching"
                job["progress"] = max(int(job.get("progress") or 0), 5)
                job["message"] = tr("正在启动本地 {cli_name} 命令行…", cli_name=cli_name)
                job["agent"] = {
                    "cli": cli_name,
                    "pid": 0,
                    "log": log_path.name,
                    "startedAt": round(time.time(), 3),
                }
                _write(store, job)

                with log_path.open("w", encoding="utf-8", errors="replace") as log_f:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(jd),
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                    )
                    with _STATE_LOCK:
                        _ACTIVE_PROCS[job_id] = proc
                    job["agent"]["pid"] = int(proc.pid)
                    job["message"] = tr("{cli_name} 已启动（PID {pid}），等待领取任务…", cli_name=cli_name, pid=proc.pid)
                    _write(store, job)

                    # Wait until process finishes or timeout / cancel
                    deadline = time.monotonic() + eff_timeout
                    while proc.poll() is None:
                        with _STATE_LOCK:
                            if job_id in _CANCELLED:
                                _terminate_proc(proc)
                                break
                        if time.monotonic() >= deadline:
                            timed_out = True
                            _terminate_proc(proc)
                            break
                        time.sleep(0.15)
            except Problem as exc:
                cur = _read_raw(store, job_id)
                if cur is not None and cur.get("stage") not in ("completed", "cancelled"):
                    cur["stage"] = "failed"
                    cur["error"] = str(exc)
                    cur["message"] = tr("启动 agent 失败")
                    _write(store, cur)
            except FileNotFoundError as exc:
                cur = _read_raw(store, job_id)
                if cur is not None and cur.get("stage") not in ("completed", "cancelled"):
                    cur["stage"] = "failed"
                    cur["error"] = tr("启动 {cli_name} 命令行失败（未找到可执行文件）：{exc}", cli_name=cli_name, exc=exc)
                    cur["message"] = tr("启动 agent 失败")
                    _write(store, cur)
            except Exception as exc:
                cur = _read_raw(store, job_id)
                if cur is not None and cur.get("stage") not in ("completed", "cancelled"):
                    cur["stage"] = "failed"
                    cur["error"] = tr("运行 {cli_name} 命令行异常：{exc}", cli_name=cli_name, exc=exc)
                    cur["message"] = tr("运行 agent 异常")
                    _write(store, cur)
            finally:
                with _STATE_LOCK:
                    _ACTIVE_PROCS.pop(job_id, None)
                if temp_cfg is not None:
                    try:
                        temp_cfg.unlink(missing_ok=True)
                    except Exception:
                        pass

            # Finalize status if the process exited without calling task_complete / task_fail
            with _STATE_LOCK:
                was_cancelled = job_id in _CANCELLED
            cur = _read_raw(store, job_id)
            if cur is None:
                return {"id": job_id, "stage": "cancelled"}
            if was_cancelled:
                if cur.get("stage") not in ("completed", "failed", "cancelled"):
                    cur["stage"] = "cancelled"
                    cur["message"] = tr("任务已取消")
                    _write(store, cur)
                return _decorate_job(cur)

            if cur.get("singleAssetId") and cur.get("stage") == "launching":
                if _single_result(store, cur):
                    return _decorate_job(cur)
            if (
                not timed_out
                and cur.get("componentWorkflow")
                and cur.get("stage") not in ("completed", "failed", "cancelled")
                and (cur.get("parallelDecision") or {}).get("mode") == "parallel"
                and (jd / "contracts" / "manifest.json").is_file()
            ):
                return run_component_parallel_job(
                    store,
                    job_id,
                    cli=cli_name,
                    mcp_port=mcp_port,
                    component_timeout_s=eff_timeout,
                )
            if cur.get("stage") not in ("completed", "failed", "cancelled"):
                tail = _tail_log(log_path, 40)
                if timed_out:
                    reason = tr("agent 超时未完成（超过 {seconds} 秒）", seconds=int(round(eff_timeout)))
                else:
                    rc = proc.returncode if proc is not None else None
                    reason = tr("agent 提前退出（退出码 {rc}）", rc=rc)
                if tail:
                    reason = tr("{reason}\n--- 日志尾部 ---\n{tail}", reason=reason, tail=tail)
                cur["stage"] = "failed"
                cur["error"] = reason
                cur["message"] = tr("agent 提前退出") if not timed_out else tr("agent 运行超时")
                _write(store, cur)
            return _decorate_job(cur)
        finally:
            with _STATE_LOCK:
                _LIVE.discard(job_id)
                _CANCELLED.discard(job_id)


# ---------------------------------------------------------------------------
# Public job lifecycle (UI / HTTP)
# ---------------------------------------------------------------------------

def _launch_in_locale(locale: str, **kwargs: Any) -> dict[str, Any]:
    """The agent thread outlives the request: its job messages keep the requester's language."""
    with use_locale(locale):
        return launch(**kwargs)


def _format_budget_line(budget: dict[str, Any] | None) -> str | None:
    if not isinstance(budget, dict):
        return None
    max_tris = budget.get("maxTriangles")
    if not isinstance(max_tris, (int, float)) or int(max_tris) <= 0:
        return None
    cat = str(budget.get("category") or budget.get("categoryLabel") or "").strip()
    plat = str(budget.get("platform") or "").strip().lower()
    plat_lbl = "Mobile" if plat == "mobile" else ("PC" if plat == "pc" else plat)
    parts = [p for p in (plat_lbl, cat) if p]
    lods = budget.get("lodLevels")
    lod_str = ""
    if isinstance(lods, list) and lods:
        lod_str = ", LOD: " + "/".join(f"{round(float(x) * 100)}%" for x in lods if isinstance(x, (int, float)))
    prefix = f"{' / '.join(parts)}, " if parts else ""
    return (
        f"- Target delivery budget (confirmed): {prefix}final low-poly <= {int(max_tris):,} tris{lod_str}. "
        f"Workflow: build a clean high-poly mesh with crisp silhouettes & bevels first (do not sacrifice detail early), "
        f"then retopo/decimate and bake normal/AO maps (e.g. model_3d refine decimate/quad_retopo with preserve_uv=true, bake_maps=true) to meet the cap."
    )


def estimate_modeling_budget(
    store: Store,
    *,
    prompt: str = "",
    platform: str = "pc",
    image_base64: str | None = None,
    asset_id: str | None = None,
    cli: str | None = None,
    timeout_s: float = 18.0,
) -> dict[str, Any]:
    """Ask the user's selected local Agent CLI to dynamically evaluate a fitting low-poly triangle budget."""
    clean_prompt = str(prompt or "").strip()
    plat = str(platform or "").strip().lower()
    if plat not in ("pc", "mobile"):
        raise Problem(422, tr("无效的目标平台：{platform}（可选：pc, mobile）", platform=platform))
    valid_cats = tuple(_load_game_budgets()["categories"])

    study_png: bytes | None = None
    if image_base64 and str(image_base64).strip():
        try:
            im = _decode_image(str(image_base64))
            im.thumbnail((512, 512))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            study_png = buf.getvalue()
        except Exception as exc:
            raise Problem(422, tr("参考图无法解码：{exc}", exc=exc)) from exc

    asset_note = ""
    if asset_id and str(asset_id).strip():
        rec = store.asset(str(asset_id).strip())
        if isinstance(rec, dict):
            asset_note = f"Editing existing asset: {rec.get('name') or asset_id}."

    if not clean_prompt and study_png is None and not asset_note:
        raise Problem(422, tr("估算建模预算至少需要提供文字描述、参考图或已有资产"))

    locale = current_locale()
    reason_lang = "Chinese" if locale.startswith("zh") else locale
    eval_lines = [
        "Evaluate a realistic game-ready final low-poly triangle cap (after high-poly sculpt + retopo/normal bake) for this 3D asset.",
        f"Target platform: {plat.upper()}.",
        *(["Inspect study.png in cwd for visual complexity."] if study_png is not None else []),
        *([asset_note] if asset_note else []),
        *([f"User request: {clean_prompt}"] if clean_prompt else []),
        "Account for visible geometry, instance counts, intended viewing distance and the target platform.",
        f'Return ONLY valid JSON: {{"maxTriangles": <int 500..250000>, "category": "<one of: {", ".join(valid_cats)}>", "lodLevels": [1.0, 0.5, 0.25, 0.1], "reason": "<one concise sentence in {reason_lang}>"}}',
    ]

    try:
        raw = agent_cli.invoke_json(
            "\n".join(eval_lines),
            store=store,
            timeout=timeout_s,
            study_png=study_png,
            cli=cli,
        )
    except Problem:
        raise
    except Exception as exc:
        raise Problem(502, tr("无法取得智能体预算估算：{exc}", exc=exc)) from exc

    if not isinstance(raw, dict):
        raise Problem(502, tr("智能体预算估算返回格式无效"))
    try:
        max_tris = int(round(float(raw.get("maxTriangles"))))
    except (TypeError, ValueError) as exc:
        raise Problem(502, tr("智能体预算估算缺少有效的 maxTriangles")) from exc
    if max_tris < 500 or max_tris > 250000:
        raise Problem(502, tr("智能体返回的 maxTriangles 超出范围（500..250000）：{val}", val=max_tris))
    cat = str(raw.get("category") or "").strip().lower()
    if cat not in valid_cats:
        raise Problem(
            502,
            tr("智能体返回了无效的资产分类：{cat}（可选：{allowed}）", cat=cat or "(empty)", allowed=", ".join(valid_cats)),
        )
    raw_lods = raw.get("lodLevels")
    lods = (
        [round(max(0.05, min(1.0, float(x))), 2) for x in raw_lods[:4] if isinstance(x, (int, float))]
        if isinstance(raw_lods, list)
        else []
    )
    if not lods:
        raise Problem(502, tr("智能体预算估算缺少有效的 lodLevels"))
    reason = str(raw.get("reason") or "").strip()[:220]
    return {
        "ok": True,
        "source": "agent",
        "platform": plat,
        "category": cat,
        "maxTriangles": max_tris,
        "lodLevels": lods,
        "reason": reason,
    }


def start_job(
    store: Store,
    *,
    image_base64: str | None = None,
    ref_image_path: str | Path | None = None,
    prompt: str = "",
    name: str | None = None,
    cli: str | None = None,
    mcp_port: int | None = None,
    timeout_s: float | None = None,
    run_async: bool = True,
    include_skills: bool = True,
    component_workflow: bool = False,
    single_quality: str | None = None,
    budget: dict[str, Any] | None = None,
    parallel_mode: str | None = None,
    parallel_concurrency: int | None = None,
) -> dict[str, Any]:
    """Create a UI-initiated modeling job and launch the local agent CLI."""
    if single_quality is not None and (component_workflow or single_quality not in ("quick", "balanced", "premium")):
        raise Problem(422, tr("请选择一种建模流程及其质量档位"))
    if parallel_mode is not None and str(parallel_mode).strip().lower() not in ("auto", "parallel", "off"):
        raise Problem(422, tr("parallel_mode 仅支持 auto、parallel 或 off"))
    if parallel_concurrency is not None and (type(parallel_concurrency) is not int or not 1 <= parallel_concurrency <= 8):
        raise Problem(422, tr("parallel_concurrency 需为 1 至 8 之间的整数"))
    prompt_s = str(prompt or "").strip()
    has_img = bool(image_base64 and str(image_base64).strip()) or bool(ref_image_path)
    if component_workflow:
        if not has_img:
            raise Problem(422, tr("请上传一张完整概念图或整机四视图"))
    if not has_img:
        raise Problem(
            422,
            tr("需要一张四视图才能评分。请上传四视图。"),
            code="NEEDS_SHEET",
            extra={"inputKind": "text", "imageGeneration": {"configured": _image_generation_configured(store)}},
        )

    # Decode or read reference image to a staging path inside a new job dir; clean up if rejected
    job_id = f"am_{uuid.uuid4().hex[:12]}"
    jd = _job_dir(store, job_id)
    jd.mkdir(parents=True, exist_ok=True)
    ref_dst = jd / "reference.png"
    try:
        if image_base64 and str(image_base64).strip():
            im = _decode_image(str(image_base64))
            im.save(ref_dst)
            im.close()
        else:
            src_p = Path(str(ref_image_path)).expanduser().resolve()
            if not src_p.is_file():
                raise Problem(404, tr("参考图不存在：{src_p}", src_p=src_p))
            with Image.open(src_p) as im:
                im.load()
                im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(ref_dst)

        is_sheet, ref_chk = (False, {}) if (component_workflow or single_quality) else _classify_four_view_sheet(ref_dst)
        if not is_sheet and not component_workflow and not single_quality:
            # Unified concept-image workflow: route to component_views so the Agent itself decides
            # whether to decompose complex multi-part concepts into 2-4 functional assemblies (each
            # with its own isolated 2x2 four-view sheet via image backend or Agent's own sheet_path)
            # or keep a single assembly for simple monolithic props.
            component_workflow = True

        cli_name, cli_exe = resolve_cli(store, cli)
    except Exception:
        shutil.rmtree(jd, ignore_errors=True)
        raise

    clean_name = (str(name or "").strip() or prompt_s[:36].strip() or tr("建模任务 {id}", id=job_id[-4:]))[:80]
    cli_cfg = get_cli_settings(store)
    eff_pmode = str(parallel_mode).strip().lower() if parallel_mode is not None else cli_cfg["componentParallelMode"]
    eff_pconc = int(parallel_concurrency) if parallel_concurrency is not None else int(cli_cfg["componentParallelConcurrency"])
    now = round(time.time(), 3)
    job: dict[str, Any] = {
        "id": job_id,
        "name": clean_name,
        "createdAt": now,
        "updatedAt": now,
        "source": "ui",
        "singleQuality": single_quality,
        "componentWorkflow": component_workflow,
        "parallelMode": eff_pmode,
        "parallelModeExplicit": parallel_mode is not None,
        "parallelConcurrency": eff_pconc,
        "includeSkills": bool(include_skills),
        "input": {
            "kind": "sheet" if is_sheet else "image",
            "prompt": (
                f"{prompt_s}\n{_format_budget_line(budget)}" if (_format_budget_line(budget) and prompt_s)
                else (_format_budget_line(budget) or prompt_s)
            ),
            "referenceFile": ref_dst.name,
            **({"budget": dict(budget)} if isinstance(budget, dict) else {}),
        },
        "stage": "queued",
        "progress": 0,
        "message": tr("已排队，等待启动 {cli_name} 命令行…", cli_name=cli_name),
        "agent": {
            "cli": cli_name,
            "pid": 0,
            "log": "agent.log",
            "startedAt": 0,
        },
        "referenceCheck": (
            {
                k: ref_chk.get(k)
                for k in ("available", "verdict", "geometryCeiling", "summary", "worstView", "crossViewAspectErrorPct", "dimensionsRatio")
            }
            if is_sheet
            else _single_image_reference_check()
        ),
        "rounds": [],
        "best": {"round": 0, "isoOverall": 0.0, "orthoGeometry": 0.0, "passed": False},
        "assetId": None,
        "deliverables": {},
        "error": None,
    }
    _write(store, job)

    with _STATE_LOCK:
        _LIVE.add(job_id)

    if run_async:
        t = threading.Thread(
            target=projects.copy_project_context(store).run,
            args=(_launch_in_locale,),
            kwargs={
                "locale": current_locale(),
                "store": store,
                "job_id": job_id,
                "cli_name": cli_name,
                "cli_exe": cli_exe,
                "mcp_port": mcp_port,
                "timeout_s": timeout_s,
            },
            daemon=True,
            name=f"agent-model-{job_id}",
        )
        t.start()
        return _decorate_job(job)

    return launch(
        store,
        job_id,
        cli_name=cli_name,
        cli_exe=cli_exe,
        mcp_port=mcp_port,
        timeout_s=timeout_s,
    )


def retry_job(
    store: Store,
    job_id: str,
    *,
    mcp_port: int | None = None,
    run_async: bool = True,
) -> dict[str, Any]:
    """Re-run a finished/failed/cancelled modeling job (`am_*` or `sa_*`) with the same reference image and budget."""
    job = get_job(store, job_id)
    if _SINGLE_JOB_ID_RE.fullmatch(job_id or ""):
        sd = _single_assets_root(store) / job_id
        jf = sd / "job.json"
        if not jf.is_file():
            raise Problem(404, tr("未找到该建模任务"))
        if _is_single_asset_lock_live(sd):
            raise Problem(409, tr("该建模任务仍在运行中"))
        raw_sa = json.loads(jf.read_text(encoding="utf-8"))
        ref_path = sd / "concept.png"
        if not ref_path.is_file():
            cands = sorted(p for p in sd.glob("concept.*") if p.is_file())
            if cands:
                ref_path = cands[0]
        if not ref_path.is_file():
            raise Problem(404, tr("原任务参考图已丢失，请重新上传参考图建模"))
        mode = str(raw_sa.get("mode") or "").strip().lower()
        single_quality = mode if mode in ("quick", "balanced", "premium") else "balanced"
        tri_budget = raw_sa.get("triangleBudget")
        budget = {"maxTriangles": int(tri_budget)} if isinstance(tri_budget, (int, float)) and tri_budget > 0 else None
        return start_job(
            store,
            ref_image_path=ref_path,
            prompt="",
            name=str(raw_sa.get("name") or job.get("name") or "").strip() or None,
            mcp_port=mcp_port,
            run_async=run_async,
            single_quality=single_quality,
            budget=budget,
        )
    if str(job.get("stage") or "") in (*ACTIVE_STAGES, "running", "planning", "component_sheets", "building"):
        raise Problem(409, tr("该建模任务仍在运行中"))
    jd = _job_dir(store, job_id)
    inp = job.get("input") or {}
    ref_name = str(inp.get("referenceFile") or "reference.png")
    ref_path = jd / ref_name
    if not ref_path.is_file():
        raise Problem(404, tr("原任务参考图已丢失，请重新上传参考图建模"))
    raw_prompt = str(inp.get("prompt") or "").strip()
    budget = inp.get("budget") if isinstance(inp.get("budget"), dict) else None
    budget_line = _format_budget_line(budget)
    if budget_line and raw_prompt.endswith(budget_line):
        raw_prompt = raw_prompt[: -len(budget_line)].rstrip("\n ")
    cli_name = str((job.get("agent") or {}).get("cli") or "").strip() or None
    return start_job(
        store,
        ref_image_path=ref_path,
        prompt=raw_prompt,
        name=str(job.get("name") or "").strip() or None,
        cli=cli_name,
        mcp_port=mcp_port,
        run_async=run_async,
        include_skills=bool(job.get("includeSkills", True)),
        component_workflow=bool(job.get("componentWorkflow", False)),
        single_quality=job.get("singleQuality"),
        budget=budget,
        parallel_mode=job.get("parallelMode") if job.get("parallelModeExplicit") else None,
        parallel_concurrency=int(job["parallelConcurrency"]) if job.get("parallelConcurrency") else None,
    )


def _delete_job_dir(store: Store, folder: Path, *, wait_s: float = 5.0) -> None:
    """Delete a job folder as a whole, or raise and leave it as it was.

    It is moved out of the job list first. Windows refuses that while a program still has one of its files open, so a job
    never ends up half deleted.
    """
    doomed = Path(tempfile.mkdtemp(prefix="deleted_job_", dir=store.stage))
    deadline = time.monotonic() + wait_s
    while True:
        try:
            os.replace(folder, doomed / folder.name)
            break
        except OSError as exc:
            if time.monotonic() >= deadline:
                doomed.rmdir()
                raise Problem(409, tr("任务文件正被其他程序占用，没有删除。请关闭占用它的程序后重试：{detail}", detail=exc),
                              code="JOB_FILES_IN_USE") from exc
            time.sleep(0.1)
    shutil.rmtree(doomed, ignore_errors=True)


def delete_job(store: Store, job_id: str) -> dict[str, Any]:
    if _SINGLE_JOB_ID_RE.fullmatch(job_id or ""):
        sd = _single_assets_root(store) / job_id
        if not (sd / "job.json").is_file():
            raise Problem(404, tr("未找到该建模任务"))
        _delete_job_dir(store, sd)
        return {"ok": True, "deleted": job_id}
    jd = _job_dir(store, job_id)
    if not (jd / "job.json").is_file():
        raise Problem(404, tr("未找到该建模任务"))
    from .component_parallel import cancel_parallel_job

    cancel_parallel_job(store, job_id, job_dir=jd)
    proc: subprocess.Popen | None = None
    with _STATE_LOCK:
        _CANCELLED.add(job_id)
        proc = _ACTIVE_PROCS.get(job_id)
    if proc is not None:
        _terminate_proc(proc)
    # Give worker thread a moment to release file handles (e.g. agent.log on Windows)
    for _ in range(25):
        with _STATE_LOCK:
            if job_id not in _ACTIVE_PROCS:
                break
        time.sleep(0.05)
    _delete_job_dir(store, jd)
    return {"ok": True, "deleted": job_id}


def cancel_job(store: Store, job_id: str) -> dict[str, Any]:
    """Stop the running CLI process and every active parallel component/assembly run."""
    if _SINGLE_JOB_ID_RE.fullmatch(job_id or ""):
        return get_job(store, job_id)
    from .component_parallel import cancel_parallel_job

    jd = _job_dir(store, job_id)
    raw = _read_raw(store, job_id)
    if raw is None:
        raise Problem(404, tr("未找到该建模任务"))
    cancel_parallel_job(store, job_id, job_dir=jd)
    proc: subprocess.Popen | None = None
    with _STATE_LOCK:
        _CANCELLED.add(job_id)
        proc = _ACTIVE_PROCS.get(job_id)
    if proc is not None:
        _terminate_proc(proc)
    with _STATE_LOCK:
        cur = _read_raw(store, job_id)
        if cur is not None and cur.get("stage") not in ("completed", "failed", "cancelled"):
            cur["stage"] = "cancelled"
            cur["message"] = tr("任务已取消")
            _write(store, cur)
            return _decorate_job(cur, store)
    return _decorate_job(raw, store)


# ---------------------------------------------------------------------------
# MCP task protocol (task_get, task_start, task_update, task_complete, task_fail)
# ---------------------------------------------------------------------------

def _load_game_budgets() -> dict[str, Any]:
    p = _budgets_path()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Problem(500, tr("无法读取游戏预算配置文件：{exc}", exc=exc)) from exc
    if not isinstance(data, dict):
        raise Problem(500, tr("游戏预算配置文件格式无效"))
    return data


def _load_initial_skills() -> dict[str, Any]:
    sdir = _skills_dir()
    out: dict[str, Any] = {"skillsDir": str(sdir), "index": None, "firstSkill": None}
    idx_p = sdir / "INDEX.md"
    first_p = sdir / "read-and-split.md"
    if idx_p.is_file():
        out["index"] = idx_p.read_text(encoding="utf-8")
    if first_p.is_file():
        out["firstSkill"] = {"name": "read-and-split", "content": first_p.read_text(encoding="utf-8")}
    return out


def _component_criteria() -> dict[str, Any]:
    return {
        "workflow": "component_views",
        "requiresAssembly": True,
        "requiresGeneratedSheets": True,
        "requiresComponentReviews": True,
        "heldOut": False,
    }


def task_get(store: Store, task_id: str, *, include_skills: bool | None = None) -> dict[str, Any]:
    raw = _read_raw(store, task_id)
    if raw is None:
        raise Problem(404, tr("未找到建模任务：{task_id}", task_id=task_id))
    jd = _job_dir(store, task_id)
    ref_file = (raw.get("input") or {}).get("referenceFile") or "reference.png"
    ref_path = (jd / str(ref_file)).resolve()
    ref_chk = raw.get("referenceCheck") or {}
    want_skills = bool(raw.get("includeSkills", True)) if include_skills is None else bool(include_skills)

    # Mark task as actively modeling once claimed by the agent
    if raw.get("stage") in ("queued", "preparing", "launching"):
        raw["stage"] = "modeling"
        raw["progress"] = max(int(raw.get("progress") or 0), 10)
        raw["message"] = tr("agent 已领取任务，开始建模…")
        _write(store, raw)

    res: dict[str, Any] = {
        "taskId": task_id,
        "inputKind": raw["input"]["kind"],
        "componentWorkflow": bool(raw.get("componentWorkflow")),
        "componentSetId": raw.get("componentSetId"),
        "parallelMode": raw.get("parallelMode") or get_cli_settings(store)["componentParallelMode"],
        "parallelConcurrency": int(raw.get("parallelConcurrency") or get_cli_settings(store)["componentParallelConcurrency"]),
        "parallelDecision": raw.get("parallelDecision"),
        "name": raw.get("name"),
        "prompt": (raw.get("input") or {}).get("prompt") or "",
        "budget": (raw.get("input") or {}).get("budget"),
        "refImagePath": str(ref_path) if ref_path.is_file() else None,
        "sessionId": task_id,
        "referenceCheck": ref_chk,
        "passCriteria": _pass_criteria_for_check(ref_chk),
        "gameBudgets": _load_game_budgets(),
        "skillsDir": str(_skills_dir()),
    }
    if raw.get("componentWorkflow"):
        budget_cfg = (raw.get("input") or {}).get("budget")
        budget_hint = (
            f"已确认最终交付面数上限为 {int(round(float(budget_cfg['maxTriangles']))):,} 面："
            "各组件先按高细节建模保证轮廓、倒角与材质精度，调用 build_game_asset(component_set_id, budget=...) 时务必传入该面数上限进行重拓扑与法线/贴图烘焙。"
            if isinstance(budget_cfg, dict) and isinstance(budget_cfg.get("maxTriangles"), (int, float))
            else ""
        )
        res["componentInstructions"] = (
            f"查看整机原图（refImagePath），由你自主判断拆件粒度并调用 model_3d(action='component_views',params={{'task_id':'{task_id}'}})。"
            "第一次调用还要在 params 里给 target_length：整个物体最长边的真实长度，单位米。"
            "已有 componentSetId 时续用该顶层 job_id。首次提交和每次修订都带 params.task_id 和最新 job_id。"
            "多部件复杂资产（建筑/要塞/载具/机甲/角色/多模块武器或机械）应按功能拆分为 2 至 4 套核心总成并逐件生成独立四视图，对称同件用 mirror_of 复用；"
            "仅当原图本身是极简单体道具（无明显可拆子总成）时才规划为 1 套总成。"
            "需要独立枢轴时让 Blender 保留网格节点，在 component_assets 对应项设 preserve_nodes=true。"
            "为每件写 description 描述外形、材质、遮挡和需排除的邻件，"
            "并用 details 字符串列表逐项列出关键结构与细节。"
            "每件的独立 2x2 白底四视图（左上斜视、右上顶视、左下正视、右下右视）有两个同等合法来源："
            "（1）若 component_views 状态里 imageRedrawAvailable 为 true，可由 AssetStudio 已配置的图像模型自动逐件生成；"
            "（2）若 imageRedrawAvailable 为 false（或你自带生图工具/生图 MCP，如 Nano Banana），由你自己用生图工具按原图逐件画出该组件的独立 2x2 白底四视图，"
            "然后直接把本地图片路径通过该件的 sheet_path 传入 component_views（AssetStudio MCP 直接支持你的脑区/工作区生成图片）。"
            "若 AssetStudio 和你自己都没有任何生图能力，请尽早用 task_fail 简明说明缺少生图能力并停止，避免浪费额度。"
            "只有对称同件可用 mirror_of。禁止从整机原图裁切拼贴或把整机原图直接当组件 sheet_path。"
            "由图像模型生成时保持服务在线并轮询。逐件检查四视图，对照原图核实结构、朝向和邻件残留，注明推断。"
            "同一总成的偏差尽量一次修完。检查 check.repairEdges 的接缝位置。"
            "参考 generationUsage 核对已用时间，同一错误重现时更换修订方法。"
            "有误时传 id 和 correction，说明保留与修正项，用上版生成图和整机图共同重生。仅部分角度有误时加 redraw_views 列出需重新生成的角度。偏差大时只修订 description 或 seed，从原图重新生成。缺少模型或无法完成时用 task_fail 说明原因。"
            "在 review 阶段核对 pendingReview 的每件图，用户要求审阅时先展示 reviewPath。"
            "用 component_views 提交 params.components=[{id, review:{accept:是否合格,sheet_sha256:该件的 sheetSha256,"
            "views:{iso:'核对结论',top:'核对结论',front:'核对结论',right:'核对结论'},"
            "details:['按清单顺序逐项写核对结论']}}]。待审核清空后再分件建模。"
            "分件建模时每一件由你自己决定怎么做（支持混合装配）：根据你自己擅长什么、手边有哪些工具、桌面端是否在线并已登录、剩余点数、本项目里各方式过去的复核分来判断，不要套用固定规则。"
            "自己用 Blender 脚本建的通过 component_assets 绑定；想用在线生成时，先阅读 provider-browser-3d 技能，再调用 provider_browser(action='generate_web', provider='tripo', file_path=该件单张干净独立视图, prompt=...)（或 meshy；切勿把 2x2 四宫格直接传给单图槽位，导出务必选 GLB+PBR）生成高模 GLB 入库后，直接把返回的 asset_id 绑定到 build_game_asset 的 component_assets 中参与统一装配与重拓扑；也可以先用在线生成出底模，再自己精修；"
            "若 provider_browser 提示桌面端未连接或未登录，则自动回退用 Blender 完成该组件，切勿卡死流程。"
            + budget_hint +
            "调用 build_game_asset(component_set_id) 装配并核对多角度、碰撞、分件和材质。"
            "逐件打开 data.componentModels[].inspectionPath，近看核对每个细节。"
            "最后用 task_complete 提交本次装配的 asset_id 和 params.deliverables.componentReviews="
            "{组件id:{accept:true,masterSha256:该件的 data.componentModels[].masterSha256,details:['按清单顺序逐项写近看结论']}}。"
            "若 clayRadialCounts 中某个视角为 uncertain，放大该视角白模逐个计数，"
            "仅为这些视角在该件记录中补充 radialReviews，例如 {front:{count:12,observation:'说明如何辨认重复单元'}}。"
            "无法确认、数量不符或细节不合格时先返工再复核。"
            "若所有组件四视图均已通过复核且 component_views 返回 parallelDecision.mode == 'parallel'，"
            "说明系统已按独立契约切入组件并行建模，此时请直接结束规划会话，勿再在当前上下文串行调用 build_game_asset。"
            "所有视图已参与建模，不报告独立留出分。"
        )
        res["passCriteria"] = _component_criteria()
    if want_skills:
        sk = _load_initial_skills()
        res["skillsIndex"] = sk["index"]
        res["firstSkill"] = sk["firstSkill"]
    else:
        res["skillsIndex"] = None
        res["firstSkill"] = None
    return res


def task_start(
    store: Store,
    *,
    ref_image_path: str | Path,
    prompt: str = "",
    name: str | None = None,
    component_workflow: bool = False,
    budget: dict[str, Any] | None = None,
    turn_id: str | None = None,
    parallel_mode: str | None = None,
    parallel_concurrency: int | None = None,
) -> dict[str, Any]:
    """Register an agent-initiated modeling task so the UI panel shows live progress."""
    if parallel_mode is not None and str(parallel_mode).strip().lower() not in ("auto", "parallel", "off"):
        raise Problem(422, tr("parallel_mode 仅支持 auto、parallel 或 off"))
    if parallel_concurrency is not None and (type(parallel_concurrency) is not int or not 1 <= parallel_concurrency <= 8):
        raise Problem(422, tr("parallel_concurrency 需为 1 至 8 之间的整数"))
    src_p = Path(str(ref_image_path)).expanduser().resolve()
    if not src_p.is_file():
        raise Problem(404, tr("参考图不存在：{src_p}", src_p=src_p))
    job_id = f"am_{uuid.uuid4().hex[:12]}"
    jd = _job_dir(store, job_id)
    jd.mkdir(parents=True, exist_ok=True)
    ref_dst = jd / "reference.png"
    with Image.open(src_p) as im:
        im.load()
        im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(ref_dst)

    is_sheet, ref_chk = _classify_four_view_sheet(ref_dst)

    prompt_s = str(prompt or "").strip()
    clean_name = (str(name or "").strip() or prompt_s[:36].strip() or tr("Agent 建模 {id}", id=job_id[-4:]))[:80]
    cli_cfg = get_cli_settings(store)
    eff_pmode = str(parallel_mode).strip().lower() if parallel_mode is not None else cli_cfg["componentParallelMode"]
    eff_pconc = int(parallel_concurrency) if parallel_concurrency is not None else int(cli_cfg["componentParallelConcurrency"])
    now = round(time.time(), 3)
    job: dict[str, Any] = {
        "id": job_id,
        "name": clean_name,
        "createdAt": now,
        "updatedAt": now,
        "source": "agent",
        **({"turnId": str(turn_id).strip()} if str(turn_id or "").strip() else {}),
        "componentWorkflow": component_workflow,
        "parallelMode": eff_pmode,
        "parallelModeExplicit": parallel_mode is not None,
        "parallelConcurrency": eff_pconc,
        "includeSkills": True,
        "input": {
            "kind": "sheet" if is_sheet else "image",
            "prompt": (
                f"{prompt_s}\n{_format_budget_line(budget)}" if (_format_budget_line(budget) and prompt_s)
                else (_format_budget_line(budget) or prompt_s)
            ),
            "referenceFile": ref_dst.name,
            **({"budget": dict(budget)} if isinstance(budget, dict) else {}),
        },
        "stage": "modeling",
        "progress": 10,
        "message": tr("agent 已发起建模任务"),
        "agent": {"cli": "mcp", "pid": 0, "log": "", "startedAt": now},
        "referenceCheck": (
            {
                k: ref_chk.get(k)
                for k in ("available", "verdict", "geometryCeiling", "summary", "worstView", "crossViewAspectErrorPct", "dimensionsRatio")
            }
            if is_sheet
            else _single_image_reference_check()
        ),
        "rounds": [],
        "best": {"round": 0, "isoOverall": 0.0, "orthoGeometry": 0.0, "passed": False},
        "assetId": None,
        "deliverables": {},
        "error": None,
    }
    _write(store, job)
    return {
        "taskId": job_id,
        "sessionId": job_id,
        "job": _decorate_job(job),
        "passCriteria": _component_criteria() if component_workflow else _pass_criteria_for_check(job["referenceCheck"]),
    }


_TERMINAL_STAGES = ("completed", "failed", "cancelled")
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SCORE_FILE = "last_fidelity.json"
_SCORE_LOG = "fidelity_log.jsonl"


def _sessions_root(store: Store) -> Path:
    return store.root / "blender_sessions"


def _captures_root(store: Store) -> Path:
    return store.root / "captures"


def _session_id_for_round(round_data: dict[str, Any], task_id: str) -> str:
    sid = str(round_data.get("session_id") or task_id).strip()
    if not _SESSION_ID_RE.fullmatch(sid):
        raise Problem(422, tr("无效的会话编号：{sid}", sid=sid))
    return sid


def _require_open_task(store: Store, task_id: str) -> dict[str, Any]:
    raw = _read_raw(store, task_id)
    if raw is None:
        raise Problem(404, tr("未找到建模任务：{task_id}", task_id=task_id))
    if raw.get("stage") in _TERMINAL_STAGES:
        raise Problem(409, tr("任务已结束（{stage}），不能再更新。需要重做请发起新任务。", stage=raw.get('stage')))
    return raw


def record_server_score(session_dir: str | Path, report: dict[str, Any]) -> dict[str, Any]:
    """Persist one server-computed fidelity report for a session and return it with its `scoreId`.

    Called only by the server's own scoring of session renders (`audit_diff`, `critic_audit`,
    `auto_refine_loop`, ...). `task_update` reads rounds from here, never from agent input.
    """
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    rec = dict(report)
    rec["scoreId"] = f"sc_{uuid.uuid4().hex[:12]}"
    rec["scoredAt"] = round(time.time(), 3)
    line = json.dumps(rec, ensure_ascii=False)
    with (sdir / _SCORE_LOG).open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    tmp = sdir / f"{_SCORE_FILE}.tmp"
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(sdir / _SCORE_FILE)
    return rec


def load_server_score(session_dir: str | Path, score_id: str | None = None) -> dict[str, Any] | None:
    """Latest server score for the session, or the one with `score_id`."""
    sdir = Path(session_dir)
    if score_id is None:
        p = sdir / _SCORE_FILE
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Problem(500, tr("无法读取评分记录文件：{exc}", exc=exc)) from exc
        if not isinstance(data, dict) or not data.get("scoreId"):
            raise Problem(500, tr("评分记录文件格式无效"))
        return data
    log_p = sdir / _SCORE_LOG
    if not log_p.is_file():
        return None
    for idx, line in enumerate(log_p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError as exc:
            raise Problem(500, tr("评分日志第 {line} 行格式无效：{exc}", line=idx, exc=exc)) from exc
        if isinstance(rec, dict) and rec.get("scoreId") == score_id:
            return rec
    return None


def task_update(
    store: Store,
    task_id: str,
    *,
    stage: str | None = None,
    progress: int | None = None,
    message: str | None = None,
    round_data: dict[str, Any] | None = None,
    deliverables: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw = _require_open_task(store, task_id)
    if stage is not None:
        st = str(stage).strip().lower()
        if st not in ACTIVE_STAGES:
            raise Problem(
                422,
                tr("无效的阶段：{stage}。task_update 只能写进行中的阶段（{stages}）；完成请调用 task_complete，失败请调用 task_fail。", stage=stage, stages=' / '.join(ACTIVE_STAGES)),
            )
        raw["stage"] = st
    if progress is not None:
        raw["progress"] = max(0, min(100, int(progress)))
    if message is not None:
        raw["message"] = str(message)[:240]
    if isinstance(deliverables, dict) and deliverables:
        raw["deliverables"] = {**(raw.get("deliverables") or {}), **deliverables}

    if isinstance(round_data, dict):
        jd = _job_dir(store, task_id)
        rounds = list(raw.get("rounds") or [])
        r_num = int(round_data.get("round") or (len(rounds) + 1))
        # Scores are taken ONLY from the server's own scoring of the session renders; any `fidelity`
        # object the agent sends is ignored, so a round cannot be reported with invented numbers.
        sess_id = _session_id_for_round(round_data, task_id)
        sess_dir = _sessions_root(store) / sess_id
        score_ref = str(round_data.get("score_id") or "").strip() or None
        srv = load_server_score(sess_dir, score_ref)
        if score_ref and srv is None:
            raise Problem(404, tr("会话 {sess_id} 里没有编号为 {score_ref} 的评分记录", sess_id=sess_id, score_ref=score_ref))
        fid = dict(srv) if srv is not None else {}
        renders_saved: dict[str, str] = {}
        raw_renders = round_data.get("renders") if isinstance(round_data.get("renders"), dict) else {}
        allowed_roots = [sess_dir.resolve(), _captures_root(store).resolve(), jd.resolve()]
        for vk, vpath in raw_renders.items():
            if not vpath:
                continue
            sp = Path(str(vpath)).expanduser()
            if not sp.is_file():
                continue
            sp_res = sp.resolve()
            # Only session renders/captures may be copied into the job folder (served to the UI).
            if sp_res.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp") or not any(
                root == sp_res or root in sp_res.parents for root in allowed_roots
            ):
                raise Problem(422, tr("渲染图只能来自本任务的建模会话或截图目录：{sp}", sp=sp))
            safe_k = re.sub(r"[^a-zA-Z0-9_-]", "", str(vk))[:20] or "view"
            dst_name = f"r{r_num}_{safe_k}{sp_res.suffix.lower()}"
            dst_p = jd / dst_name
            if sp_res != dst_p.resolve():
                shutil.copy2(sp_res, dst_p)
            renders_saved[str(vk)] = dst_name

        entry = {
            "round": r_num,
            "fidelity": fid,
            "scored": srv is not None,
            "scoreId": (srv or {}).get("scoreId"),
            "sessionId": sess_id,
            "renders": renders_saved,
            "note": str(round_data.get("note") or "")[:400],
            "ts": round(time.time(), 3),
        }
        # Replace if same round number exists, else append
        replaced = False
        for i, existing in enumerate(rounds):
            if int(existing.get("round") or 0) == r_num:
                rounds[i] = entry
                replaced = True
                break
        if not replaced:
            rounds.append(entry)
        rounds.sort(key=lambda item: int(item.get("round") or 0))
        raw["rounds"] = rounds
        raw["best"] = _evaluate_best(rounds, raw.get("referenceCheck"))

    _write(store, raw)
    return _decorate_job(raw)


def prepare_component_task(store: Store, task_id: str, parent: str | None, params: dict) -> dict:
    """Only allow component tasks to use their own input and latest revision."""
    raw = _require_open_task(store, task_id)
    if not raw.get("componentWorkflow"):
        raise Problem(422, tr("该任务采用独立留出评分，不能切换为组件装配"))
    if raw.get("componentSetId") != parent:
        raise Problem(409, tr("请使用任务最新的 componentSetId 作为 job_id"))
    if {"ref_4view_path", "ref_image_path"} & params.keys():
        raise Problem(422, tr("绑定任务时自动读取原图，无需另传路径"))
    if parent is None:
        ref = _job_dir(store, task_id) / "reference.png"
        key = "ref_4view_path" if raw["input"]["kind"] == "sheet" else "ref_image_path"
        params[key] = str(ref)
    return params


def attach_component_set(store: Store, task_id: str, parent: str | None, set_id: str) -> None:
    from .component_sheets import _folder, load_set

    if parent == set_id:
        return
    data = load_set(store, set_id)
    if data["parentId"] != parent:
        raise Problem(409, tr("组件参考集版本不匹配"))
    with Image.open(_job_dir(store, task_id) / "reference.png") as ref, Image.open(
        _folder(store, set_id) / "source.png"
    ) as source:
        if ref.size != source.size or ref.convert("RGBA").tobytes() != source.convert("RGBA").tobytes():
            raise Problem(409, tr("参考集原图与任务不一致"))
    with _STATE_LOCK:
        raw = _require_open_task(store, task_id)
        if not raw.get("componentWorkflow") or raw.get("componentSetId") != parent:
            raise Problem(409, tr("任务已更改，请获取最新版本"))
        raw["componentSetId"] = set_id
        raw["message"] = {
            "planning": tr("正在规划组件"),
            "generating": tr("已提交组件四视图生成任务"),
            "incomplete": tr("部分组件需重新生成"),
            "review": tr("正在复核组件四视图") if data.get("pendingReview") else tr("组件四视图已核对"),
        }[data["stage"]]
        if data["stage"] == "review" and (data.get("missingComponents") or data.get("planChanges")):
            raw["message"] = tr("原图清单未完成，请核对缺件与细节变更")
        elif data["stage"] == "review" and not data.get("pendingReview"):
            from .component_contracts import (
                build_contracts_from_component_set,
                decide_parallel_mode,
                write_component_contracts,
            )

            budget_cfg = (raw.get("input") or {}).get("budget") or {}
            budget_cat = str(budget_cfg.get("category") or "").strip() or None
            manifest = build_contracts_from_component_set(
                data,
                job_id=task_id,
                overall_budget=budget_cfg.get("maxTriangles"),
                platform=str(budget_cfg.get("platform") or "pc"),
                category=budget_cat,
                include_budget=bool(budget_cat),
                budgets_data=_load_game_budgets(),
            )
            cli_cfg = get_cli_settings(store)
            override = raw.get("parallelMode") if raw.get("parallelModeExplicit") else None
            decision = decide_parallel_mode(
                manifest,
                setting_mode=cli_cfg["componentParallelMode"],
                job_mode_override=override,
                budgets=_load_game_budgets(),
            )
            write_component_contracts(_job_dir(store, task_id), manifest, decision=decision)
            raw["parallelDecision"] = decision
            raw.pop("parallelDecisionError", None)
        _write(store, raw)


def component_status(store: Store, task_id: str) -> dict:
    from .component_parallel import load_parallel_state
    from .component_sheets import load_set

    job = get_job(store, task_id)
    ident = job.get("componentSetId")
    jdir = _job_dir(store, task_id)
    pstate = load_parallel_state(jdir)
    if not ident:
        if pstate is not None:
            return {
                "id": None,
                "stage": pstate.get("stage") or "building",
                "count": len(pstate.get("order") or []),
                "errors": [],
                "components": [],
                "parallelDecision": pstate.get("decision") or job.get("parallelDecision"),
                "parallel": pstate,
            }
        raise Problem(404, tr("任务尚未准备组件图"))
    data = load_set(store, ident)
    keys = (
        "id", "stage", "count", "activeComponent", "errors", "workflow",
        "imageModel", "imageRedrawAvailable", "pendingReview", "inventory", "missingComponents", "planChanges", "generationPlan",
        "generationUsage",
    )
    status = {k: data[k] for k in keys if k in data}
    if job.get("parallelDecision"):
        status["parallelDecision"] = job["parallelDecision"]
    if pstate is not None:
        status["parallel"] = pstate
        if not status.get("parallelDecision") and pstate.get("decision"):
            status["parallelDecision"] = pstate["decision"]
    labels = {item["id"]: item.get("label") for item in data.get("specs", [])}
    if status.get("activeComponent"):
        status["activeLabel"] = labels.get(status["activeComponent"]) or status["activeComponent"]
    status["components"] = []
    for row in data["components"]:
        fields = ("id", "label", "source", "mirrorOf", "instanceOf", "check", "warnings", "method", "details")
        item = {k: row[k] for k in fields if k in row}
        if generation := row.get("generation"):
            item["generation"] = {
                k: generation[k] for k in (
                    "model", "seed", "description", "sourceSha256", "correction", "draftSha256",
                    "redrawViews", "redrawBoxes", "rejectedSeed", "viewNotes",
                    "retryReason", "isolationSha256",
                ) if k in generation
            }
        if review := row.get("review"):
            item["review"] = {k: review[k] for k in ("accept", "views", "details") if k in review}
        item["views"] = {key: {"source": value["source"]} for key, value in row.get("views", {}).items()}
        item["sheetUrl"] = f"/production/agent-model/jobs/{task_id}/components/{ident}/{row['id']}.png"
        status["components"].append(item)
    return status


def component_image(store: Store, task_id: str, set_id: str, component_id: str) -> Path:
    from .component_sheets import _folder

    status = component_status(store, task_id)
    item = next((row for row in status["components"] if row["id"] == component_id), None)
    if status["id"] != set_id or not item:
        raise Problem(404, tr("找不到当前任务对应的组件图"))
    root = _folder(store, set_id) / "parts"
    path = (root / item.get("mirrorOf", item["id"]) / "sheet.png").resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise Problem(404, tr("找不到当前任务对应的组件图"))
    return path


def _review_clay_counts(model: dict, evidence: Any) -> dict:
    """Require an observed count and finding for each inconclusive clay projection."""
    key = model["id"]
    uncertain = {}
    for view, check in model.get("clayRadialCounts", {}).items():
        if check["status"] == "mismatch":
            raise Problem(422, tr("{key} 的 {view} 白模重复结构预期 {expected} 个，实际检测到 {count} 个，请重建并复核", key=key, view=view, expected=check['expected'], count=check['count']))
        if check["status"] == "uncertain":
            uncertain[view] = check["expected"]
    if not isinstance(evidence, dict) or evidence.keys() != uncertain.keys():
        if not uncertain:
            raise Problem(422, tr("{key} 没有待确认的白模计数，请移除 radialReviews", key=key))
        raise Problem(422, tr("{key} 请仅为白模计数不确定的视角 {views} 提交 radialReviews，逐项填写 count 和 observation", key=key, views=', '.join(uncertain)))
    confirmed = {}
    for view, expected in uncertain.items():
        row = evidence[view]
        field = f"{key}.radialReviews.{view}"
        if not isinstance(row, dict) or set(row) != {"count", "observation"}:
            raise Problem(422, tr("{field} 需且仅需填写 count 和 observation", field=field))
        if type(row["count"]) is not int or row["count"] != expected:
            raise Problem(422, tr("{field}.count 需为白模实测的整数，预期 {expected} 个，数量不符请重建后复核", field=field, expected=expected))
        note = row["observation"]
        if not isinstance(note, str) or not note.strip() or len(note) > 600:
            raise Problem(422, tr("{field}.observation 需描述该视角白模的计数依据，最多 600 字", field=field))
        confirmed[view] = {"count": row["count"], "observation": note.strip()}
    return confirmed


def _complete_assembly(store: Store, raw: dict, aid: str, reviews: Any = None) -> dict:
    from .component_build import reviewed_inputs
    from .component_sheets import detail_findings
    from .store import file_digest

    ident = raw.get("componentSetId")
    if not ident:
        raise Problem(422, tr("请先使用 task_id 准备并复核组件图"))
    data, _ = reviewed_inputs(store, ident)
    operation = next((row["operation"] for row in store.history(aid)
                      if row["asset"] == aid and row["operation"].get("kind") == "build_game_asset"
                      and row["operation"].get("componentSetId") == ident), None)
    if not operation:
        raise Problem(422, tr("请交付本次组件参考集装配入库的模型"))
    path = store.resolve(operation["report"]).resolve()
    folder = path.parent
    if path.name != "report.json" or folder.parent != (store.exports / "game_assets").resolve():
        raise Problem(409, tr("装配报告路径不匹配"))
    def _expected_component_ids(items):
        ids = []
        for v in items:
            if "mirrorOf" not in v and "instanceOf" not in v and isinstance(v.get("placements"), list) and v["placements"]:
                for idx, pl in enumerate(v["placements"]):
                    ids.append(str(pl.get("id") or (v["id"] if idx == 0 else f"{v['id']}_{idx + 1}")))
            else:
                ids.append(v["id"])
        return ids

    try:
        report = json.loads(path.read_text("utf8"))
        valid = (file_digest(path) == operation.get("reportSha256")
                 and report["componentSetId"] == ident
                 and report["lods"][0]["sha256"] == file_digest(store.asset_path(aid))
                 == file_digest(folder / "game" / "lod0.glb")
                 and report["master"]["sha256"] == operation["masterSha256"] == file_digest(folder / "master.glb")
                 and _expected_component_ids(data["components"]) == [v["id"] for v in report["components"]]
                 and {v["id"]: v["sheetSha256"] for v in data["components"] if "mirrorOf" not in v and "instanceOf" not in v}
                 == {v["id"]: v["sheetSha256"] for v in report["componentModels"]})
    except (KeyError, IndexError, OSError, ValueError, TypeError) as exc:
        raise Problem(409, tr("装配报告或交付文件缺失")) from exc
    if not valid:
        raise Problem(409, tr("装配报告与组件或库内模型不匹配"))
    independent = {row["id"]: row for row in data["components"] if "mirrorOf" not in row and "instanceOf" not in row}
    if not isinstance(reviews, dict) or reviews.keys() != independent.keys():
        raise Problem(422, tr("请打开每件 inspectionPath，对照生成图检查彩色与白模，再提交 deliverables.componentReviews"))
    findings = {}
    for model in report["componentModels"]:
        key = model["id"]
        record = reviews[key]
        if not isinstance(record, dict):
            raise Problem(422, tr("componentReviews.{key} 需提交近看复核记录", key=key))
        unknown = set(record) - {"accept", "masterSha256", "details", "radialReviews"}
        if unknown:
            raise Problem(422, tr("componentReviews.{key} 包含未知字段 {fields}", key=key, fields=sorted(unknown)))
        if type(record.get("accept", True)) is not bool:
            raise Problem(422, tr("componentReviews.{key}.accept 需为布尔值", key=key))
        if record.get("accept") is False:
            raise Problem(422, tr("{key} 近看复核未通过（accept=false），请修订模型并重新装配复核", key=key))
        radial = _review_clay_counts(model, record.get("radialReviews", {}))
        renders = model.get("inspectionRenders", {})
        if (not model.get("inspectionPath") or not (folder / model["inspectionPath"]).is_file()
                or len(renders) != 6 or any(
                    not files.get(mode) or not (folder / files[mode]).is_file()
                    for files in renders.values() for mode in ("color", "clay")
                )):
            raise Problem(422, tr("{key} 缺少逐件检查图，请调整模型后重新装配", key=key))
        sheet = folder / model["sheetPath"]
        if not sheet.is_file() or file_digest(sheet) != model["sheetSha256"]:
            raise Problem(409, tr("{key} 对照页引用的组件四视图已变化，请重新装配", key=key))
        master = folder / model["masterPath"]
        if (record.get("masterSha256") != model["masterSha256"]
                or not master.is_file() or file_digest(master) != model["masterSha256"]):
            raise Problem(409, tr("{key} 近看复核记录与组件模型版本不一致", key=key))
        findings[key] = {
            "masterSha256": model["masterSha256"],
            "details": detail_findings(record.get("details"), independent[key]["details"]),
            **({"accept": True} if "accept" in record else {}),
            **({"radialReviews": radial} if radial else {}),
        }
    with _STATE_LOCK:
        current = _require_open_task(store, raw["id"])
        if current.get("componentSetId") != ident:
            raise Problem(409, tr("任务已修订，请重新装配"))
        current.update(stage="completed", progress=100, error=None, assetId=aid,
                       best={"passed": False, "heldOut": False, "round": 0, "isoOverall": 0, "orthoGeometry": 0},
                       message=tr("已装配 {n} 个组件，未做独立留出评分", n=len(data['components'])),
                       deliverables={"reportPath": str(path), "masterPath": str(folder / "master.glb"),
                                     "componentReviews": findings,
                                     "bundlePath": str(folder / "godot.zip"),
                                     "engineBundlePath": str(folder / report["engineBundle"]) if report.get("engineBundle") else None})
        return _decorate_job(_write(store, current))


def task_complete(
    store: Store,
    task_id: str,
    *,
    asset_id: str,
    deliverables: dict[str, Any] | None = None,
    component_reviews: Any = None,
) -> dict[str, Any]:
    raw = _require_open_task(store, task_id)
    aid = str(asset_id or "").strip()
    if not aid:
        raise Problem(422, tr("task_complete 需要提供 asset_id"))
    try:
        store.asset(aid)
    except Problem as exc:
        raise Problem(404, tr("无法完成任务：资产库里没有 asset_id={aid} 的模型，请先交付入库", aid=aid)) from exc

    if raw.get("componentWorkflow"):
        reviews = deliverables.get("componentReviews") if isinstance(deliverables, dict) else component_reviews
        return _complete_assembly(store, raw, aid, reviews)

    rounds = list(raw.get("rounds") or [])
    if not rounds:
        raise Problem(422, tr("无法完成任务：尚未上报任何评分轮次，且最后一轮必须包含斜视图（iso）评分"))
    last_round = rounds[-1]
    last_fid = last_round.get("fidelity") if isinstance(last_round.get("fidelity"), dict) else {}
    last_pv = last_fid.get("perView") if isinstance(last_fid.get("perView"), dict) else {}
    if not (bool(last_fid.get("isoScored")) and isinstance(last_pv.get("iso"), dict)):
        raise Problem(422, tr("无法完成任务：最后一轮评分缺少已对齐相机的斜视图（iso）成绩，不得在未考核斜视图时完成"))
    if not _iso_held_out_scored(last_fid):
        raise Problem(422, tr("无法完成任务：最后一轮的斜视图已被用于建模（construction），不能作为考核成绩"))

    best = _evaluate_best(rounds, raw.get("referenceCheck"))
    raw["best"] = best
    raw["assetId"] = aid
    if isinstance(deliverables, dict) and deliverables:
        raw["deliverables"] = {**(raw.get("deliverables") or {}), **deliverables}
    raw["stage"] = "completed"
    raw["progress"] = 100
    raw["error"] = None
    raw["message"] = (
        tr("建模完成并达标（斜视 {isoOverall} / 正交几何 {orthoGeometry}）", isoOverall=f"{best['isoOverall']:.1f}", orthoGeometry=f"{best['orthoGeometry']:.1f}")
        if best["passed"]
        else tr("建模完成但未达标（斜视 {isoOverall} / 正交几何 {orthoGeometry}）", isoOverall=f"{best['isoOverall']:.1f}", orthoGeometry=f"{best['orthoGeometry']:.1f}")
    )
    _write(store, raw)
    return _decorate_job(raw)


def task_fail(store: Store, task_id: str, *, reason: str) -> dict[str, Any]:
    raw = _require_open_task(store, task_id)
    msg = str(reason or tr("建模失败")).strip()
    raw["stage"] = "failed"
    raw["error"] = msg
    raw["message"] = msg[:160]
    _write(store, raw)
    return _decorate_job(raw)


def run_component_parallel_job(
    store: Store,
    job_id: str,
    *,
    cli: str | None = None,
    mcp_port: int | None = None,
    concurrency: int | None = None,
    component_timeout_s: float | None = None,
    assembly_timeout_s: float | None = None,
    resume: bool = False,
    run_assembly_agent: bool = True,
    run_post_steps: bool = True,
    post_steps_fn: Any = None,
    build_cmd_fn: Any = None,
    manifest_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute (or resume) the isolated parallel component + assembly pipeline for `job_id`."""
    from .component_contracts import build_contracts_from_component_set, decide_parallel_mode
    from .component_parallel_assembly import execute_component_parallel_pipeline
    from .component_sheets import load_set

    raw = _read_raw(store, job_id)
    if raw is None:
        raise Problem(404, tr("未找到建模任务：{task_id}", task_id=job_id))
    jd = _job_dir(store, job_id)
    cli_name, cli_exe = resolve_cli(store, cli or (raw.get("agent") or {}).get("cli"))
    cli_cfg = get_cli_settings(store)
    eff_conc = int(concurrency or raw.get("parallelConcurrency") or cli_cfg["componentParallelConcurrency"])
    default_t = float(os.getenv("ASSET_STUDIO_AGENT_TIMEOUT_S") or (cli_cfg["timeoutMinutes"] * 60))
    eff_comp_t = float(component_timeout_s if component_timeout_s is not None else default_t)
    eff_asm_t = float(assembly_timeout_s if assembly_timeout_s is not None else min(default_t, 900.0))

    if manifest_override is not None:
        manifest = manifest_override
    else:
        mp = jd / "contracts" / "manifest.json"
        if mp.is_file():
            manifest = json.loads(mp.read_text(encoding="utf-8"))
        elif raw.get("componentSetId"):
            cs_data = load_set(store, str(raw["componentSetId"]))
            bcfg = (raw.get("input") or {}).get("budget") or {}
            manifest = build_contracts_from_component_set(
                cs_data,
                job_id=job_id,
                overall_budget=bcfg.get("maxTriangles"),
                platform=str(bcfg.get("platform") or "pc"),
                category=str(bcfg.get("category") or "").strip() or None,
                budgets_data=_load_game_budgets(),
            )
        else:
            raise Problem(422, tr("任务尚未生成组件契约，无法启动组件并行建模"))

    override = raw.get("parallelMode") if raw.get("parallelModeExplicit") else None
    decision = raw.get("parallelDecision") or decide_parallel_mode(
        manifest,
        setting_mode=cli_cfg["componentParallelMode"],
        job_mode_override=override,
        budgets=_load_game_budgets(),
    )

    with _STATE_LOCK:
        was_live = job_id in _LIVE
        _LIVE.add(job_id)
        raw["stage"] = "modeling"
        raw["parallelDecision"] = decision
        raw["canResumeParallel"] = False
        raw["message"] = tr("正在并行建模 {n} 个独立组件…", n=len(manifest.get("components") or []))
        _write(store, raw)

    try:
        ref_file = (raw.get("input") or {}).get("referenceFile") or "reference.png"
        concept_path = jd / str(ref_file)
        state = execute_component_parallel_pipeline(
            store,
            job_id=job_id,
            job_dir=jd,
            manifest=manifest,
            decision=decision,
            cli_name=cli_name,
            cli_exe=cli_exe,
            mcp_port=mcp_port,
            concept_image_path=concept_path if concept_path.is_file() else None,
            concurrency=eff_conc,
            component_timeout_s=eff_comp_t,
            assembly_timeout_s=eff_asm_t,
            resume=resume,
            run_assembly_agent=run_assembly_agent,
            run_post_steps=run_post_steps,
            post_steps_fn=post_steps_fn,
            build_cmd_fn=build_cmd_fn,
            name=raw.get("name"),
        )
        cur = _read_raw(store, job_id) or raw
        asm = state.get("assembly") or {}
        if state.get("stage") == "completed":
            cur.update(
                stage="completed",
                progress=100,
                assetId=asm.get("assetId"),
                deliverables=asm.get("delivery") or {},
                error=None,
                message=tr("已完成 {n} 个组件的独立并行建模与装配", n=len(state.get("order") or [])),
            )
        elif state.get("stage") == "cancelled":
            cur.update(stage="cancelled", message=tr("任务已取消"))
        else:
            cur.update(
                stage="failed",
                canResumeParallel=True,
                error=state.get("error") or asm.get("error") or tr("组件并行建模失败"),
                message=tr("组件并行建模未完成，可重试失败组件"),
            )
        _write(store, cur)
        return _decorate_job(cur, store)
    finally:
        if not was_live:
            with _STATE_LOCK:
                _LIVE.discard(job_id)


def refine_model_with_cli(
    store: Store,
    *,
    asset_id: str | None = None,
    instruction: str = "",
    parts: list[str] | None = None,
    snips: list[dict[str, Any]] | None = None,
    reference_image_base64: str | None = None,
    attachments: list[dict[str, Any]] | None = None,
    job_id: str | None = None,
    script_path: str | None = None,
    mcp_port: int | None = None,
    cli: str | None = None,
    timeout_s: float | None = None,
    turn_id: str | None = None,
    cancel_event: threading.Event | None = None,
    work_dir_override: Path | None = None,
    resume_id: str | None = None,
    is_retry: bool = False,
    budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a 3D workshop natural-language instruction via the user's selected local Agent CLI.

    The Agent receives the current viewport context (loaded asset, highlighted parts, red-circled snips,
    optional reference image) and autonomously decides whether to modify the current model, create a new
    one, or inspect/answer. When `work_dir_override` is supplied (for persistent live turns), materialized
    snips/reference images and intermediate scripts remain in place on failure/timeout so retries resume
    with full context.
    """
    clean_inst = str(instruction or "").strip()
    clean_parts = [str(p).strip() for p in (parts or []) if str(p).strip()][:24]
    raw_snips = [s for s in (snips or []) if isinstance(s, dict) and s.get("imageDataUrl")][:4]
    has_ref_img = bool(reference_image_base64 and str(reference_image_base64).strip())
    att_lines = agent_cli.format_attachments_lines(store, attachments)
    existing_snips = sorted(work_dir_override.glob("snip_*.png")) if (work_dir_override and work_dir_override.is_dir()) else []
    existing_ref = (work_dir_override / "reference.png") if (work_dir_override and (work_dir_override / "reference.png").is_file()) else None
    if not clean_inst and not raw_snips and not has_ref_img and not att_lines and not existing_snips and existing_ref is None:
        raise Problem(422, tr("请输入建模或修改指令，或先在视口圈选区域"))

    clean_asset_id = str(asset_id or "").strip() or None
    record: dict[str, Any] | None = None
    glb_path: Path | None = None
    if clean_asset_id:
        record = store.asset(clean_asset_id)
        if record is None:
            raise Problem(404, tr("未找到要修改的 3D 模型资产"))
        glb_path = store.asset_path(clean_asset_id)
        if not glb_path or not glb_path.is_file():
            raise Problem(404, tr("当前 3D 模型文件不存在"))

    before_ids = {a["id"] for a in store.list_assets()}
    related_script: str | None = None
    if script_path is not None and str(script_path).strip():
        sp = Path(str(script_path).strip()).expanduser().resolve()
        if not sp.is_file():
            raise Problem(422, tr("指定的建模脚本文件不存在：{path}", path=str(script_path)))
        related_script = str(sp)

    import contextlib

    ctx_mgr = (
        contextlib.nullcontext(work_dir_override)
        if work_dir_override is not None
        else tempfile.TemporaryDirectory(
            prefix="assetstudio_model_turn_", dir=agent_cli.agent_scratch_root(store), ignore_cleanup_errors=True
        )
    )
    with ctx_mgr as dir_val:
        work_dir = Path(dir_val)
        work_dir.mkdir(parents=True, exist_ok=True)
        snip_paths: list[str] = []
        if raw_snips:
            for idx, snip in enumerate(raw_snips, start=1):
                try:
                    im = _decode_image(str(snip.get("imageDataUrl") or ""))
                except Exception as exc:
                    raise Problem(422, tr("第 {index} 张局部截图无法解码：{exc}", index=idx, exc=exc)) from exc
                sp = work_dir / f"snip_{idx}.png"
                im.save(sp, format="PNG")
                label = str(snip.get("label") or f"snip_{idx}").strip()
                snip_paths.append(f"- {label}: {sp}")
        else:
            for idx, sp in enumerate(sorted(work_dir.glob("snip_*.png")), start=1):
                snip_paths.append(f"- snip_{idx}: {sp}")

        ref_img_path: Path | None = None
        if has_ref_img:
            try:
                im = _decode_image(str(reference_image_base64))
            except Exception as exc:
                raise Problem(422, tr("参考图无法解码：{exc}", exc=exc)) from exc
            ref_img_path = work_dir / "reference.png"
            im.save(ref_img_path, format="PNG")
        elif (work_dir / "reference.png").is_file():
            ref_img_path = work_dir / "reference.png"

        lines = [
            "You are operating in AssetStudio 3D Model Workshop (MCP scope=model_3d: model_3d, assets, studio_info).",
            *projects.agent_lines(store),
        ]
        if is_retry:
            lines.append("- Retry notice: previous run was interrupted; cwd retains earlier snips, reference images, and scripts. Resume remaining work without redoing finished steps.")
        if clean_asset_id and record is not None and glb_path is not None:
            lines.extend([
                f"- Active viewport asset ID: {clean_asset_id}",
                f"- Active model name: {record.get('name') or clean_asset_id}",
                f"- Active GLB path: {glb_path}",
            ])
        else:
            lines.append("- Active viewport: empty (no model loaded).")
        if job_id:
            lines.append(f"- Related job ID: {job_id}")
        if related_script:
            lines.append(f"- Related modeling script (prefer editing & re-exporting for local changes): {related_script}")
        if clean_parts:
            lines.append(f"- Highlighted parts: {', '.join(clean_parts)}")
        if snip_paths:
            lines.append("- Viewport red-circled snips (inspect first):\n" + "\n".join(snip_paths))
        if ref_img_path is not None:
            lines.append(f"- Attached reference image: {ref_img_path}")
        if att_lines:
            lines.extend(att_lines)
        budget_line = _format_budget_line(budget)
        if budget_line:
            lines.append(budget_line)
        default_inst = (
            "Inspect and process the attached local file(s) in the 3D workshop."
            if att_lines
            else "Fix clipping, floating parts, or alignment shown in the circled snips."
        )
        lines.append(f"- User request: {clean_inst or default_inst}")
        lines.append(
            "Infer intent automatically from context and execute directly:\n"
            "1. Modify current model (snips/parts attached or user requests edits/tweaks/fixes): edit the active GLB or related script via model_3d(refine/blender_session/blender_build), keep untouched parts intact, and import the updated GLB. Do NOT restart create_asset/asset_views on an existing model.\n"
            "2. Create new model (user asks for a new asset or viewport is empty): build high-poly first via model_3d(blender_build/blender_session), unwrap clean UVs + PBR materials, then retopo/bake if a budget is set, and import the new GLB.\n"
            "3. Inspection/question: inspect via MCP and answer concisely.\n"
            "Reply concisely in the user's language with the outcome and new asset ID (if any)."
        )

        eff_timeout = float(
            timeout_s
            if timeout_s is not None
            else float(os.getenv("ASSET_STUDIO_AGENT_TIMEOUT_S") or (get_cli_settings(store)["timeoutMinutes"] * 60))
        )
        eff_timeout = max(30.0, eff_timeout)

        res = agent_cli.run_mcp_turn(
            store,
            "\n".join(lines),
            timeout=eff_timeout,
            mcp_port=mcp_port,
            cli=cli,
            scope="model_3d",
            work_dir_override=work_dir,
            turn_id=turn_id,
            resume_id_override=resume_id,
            cancel_event=cancel_event,
        )

    after_assets = store.list_assets()
    new_assets = [a for a in after_assets if a["id"] not in before_ids]
    new_assets.sort(key=lambda a: float(a.get("createdAt") or 0.0), reverse=True)
    new_asset_id = new_assets[0]["id"] if new_assets else None

    return {
        "ok": True,
        "assetId": new_asset_id or clean_asset_id,
        "createdNewAsset": new_asset_id is not None,
        "cli": res["cli"],
        "label": res["label"],
        "reply": res["reply"],
        "toolLogs": res["toolLogs"],
    }


def _spawn_refine_turn_worker(
    store: Store,
    *,
    turn_id: str,
    cancel_ev: threading.Event,
    work_dir: Path,
    asset_id: str | None,
    instruction: str,
    parts: list[str],
    snips: list[dict[str, Any]],
    reference_image_base64: str | None,
    attachments: list[dict[str, Any]] | None,
    job_id: str | None,
    mcp_port: int | None,
    cli_name: str | None,
    timeout_s: float | None,
    resume_id: str | None = None,
    is_retry: bool = False,
    budget: dict[str, Any] | None = None,
) -> None:
    locale = current_locale()

    def _worker() -> None:
        with use_locale(locale):
            try:
                res = refine_model_with_cli(
                    store,
                    asset_id=asset_id,
                    instruction=instruction,
                    parts=parts,
                    snips=snips,
                    reference_image_base64=reference_image_base64,
                    attachments=attachments,
                    job_id=job_id,
                    mcp_port=mcp_port,
                    cli=cli_name,
                    timeout_s=timeout_s,
                    turn_id=turn_id,
                    cancel_event=cancel_ev,
                    work_dir_override=work_dir,
                    resume_id=resume_id,
                    is_retry=is_retry,
                    budget=budget,
                )
                agent_cli.finish_live_turn(
                    turn_id,
                    status="completed",
                    reply=res["reply"],
                    tool_logs=res.get("toolLogs") or [],
                    asset_id=res.get("assetId"),
                    created_new_asset=bool(res.get("createdNewAsset")),
                    result=res,
                    cleanup_work_on_success=True,
                )
            except Problem as exc:
                status = "cancelled" if exc.code == "TURN_CANCELLED" or cancel_ev.is_set() else "failed"
                agent_cli.append_turn_event(turn_id, "error" if status == "failed" else "status", str(exc))
                agent_cli.finish_live_turn(turn_id, status=status, error=str(exc), cleanup_work_on_success=False)
            except Exception as exc:
                msg = str(exc) or tr("Agent 执行异常")
                agent_cli.append_turn_event(turn_id, "error", msg)
                agent_cli.finish_live_turn(turn_id, status="failed", error=msg, cleanup_work_on_success=False)

    threading.Thread(target=projects.copy_project_context(store).run, args=(_worker,), daemon=True, name=f"agent-turn-{turn_id}").start()


def start_refine_turn(
    store: Store,
    *,
    asset_id: str | None = None,
    instruction: str = "",
    parts: list[str] | None = None,
    snips: list[dict[str, Any]] | None = None,
    reference_image_base64: str | None = None,
    attachments: list[dict[str, Any]] | None = None,
    job_id: str | None = None,
    mcp_port: int | None = None,
    cli: str | None = None,
    timeout_s: float | None = None,
    budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Start an async 3D workshop Agent turn with persistent failure context."""
    clean_inst = str(instruction or "").strip()
    clean_parts = [str(p).strip() for p in (parts or []) if str(p).strip()][:24]
    raw_snips = [s for s in (snips or []) if isinstance(s, dict) and s.get("imageDataUrl")][:4]
    has_ref_img = bool(reference_image_base64 and str(reference_image_base64).strip())
    clean_attachments = [a for a in (attachments or []) if isinstance(a, dict) and str(a.get("path") or "").strip()][:12]
    has_att = bool(agent_cli.format_attachments_lines(store, clean_attachments))
    if not clean_inst and not raw_snips and not has_ref_img and not has_att:
        raise Problem(422, tr("请输入建模或修改指令，或先在视口圈选区域"))

    clean_asset_id = str(asset_id or "").strip() or None
    if clean_asset_id:
        if store.asset(clean_asset_id) is None:
            raise Problem(404, tr("未找到要修改的 3D 模型资产"))
        glb_path = store.asset_path(clean_asset_id)
        if not glb_path or not glb_path.is_file():
            raise Problem(404, tr("当前 3D 模型文件不存在"))

    cli_name, _cli_exe = resolve_cli(store, cli)
    label = agent_cli.active_cli_label(store, cli_name)
    retry_spec = {
        "kind": "model_3d",
        "assetId": clean_asset_id,
        "instruction": clean_inst,
        "parts": clean_parts,
        "attachments": clean_attachments,
        "jobId": job_id,
        "cli": cli_name,
        **({"budget": dict(budget)} if isinstance(budget, dict) else {}),
    }
    turn_snapshot, cancel_ev = agent_cli.create_live_turn(
        clean_inst or (tr("处理已附加的文件") if has_att else tr("按视口红圈标注修改模型")),
        store=store,
        scope="model_3d",
        cli=cli_name,
        label=label,
        meta={
            "assetId": clean_asset_id,
            "snipCount": len(raw_snips),
            "parts": clean_parts,
            "hasRefImage": has_ref_img,
            "attachmentCount": len(clean_attachments),
            **({"budget": dict(budget)} if isinstance(budget, dict) else {}),
        },
        retry_spec=retry_spec,
        allocate_work_dir=True,
    )
    turn_id = turn_snapshot["id"]
    work_dir = agent_cli._turn_dir(store, turn_id) / "work"
    _spawn_refine_turn_worker(
        store,
        turn_id=turn_id,
        cancel_ev=cancel_ev,
        work_dir=work_dir,
        asset_id=clean_asset_id,
        instruction=clean_inst,
        parts=clean_parts,
        snips=raw_snips,
        reference_image_base64=reference_image_base64,
        attachments=clean_attachments,
        job_id=job_id,
        mcp_port=mcp_port,
        cli_name=cli_name,
        timeout_s=timeout_s,
        budget=budget,
    )
    return turn_snapshot


def retry_refine_turn(
    store: Store,
    *,
    turn_id: str,
    raw_ctx: dict[str, Any],
    cancel_ev: threading.Event,
    mcp_port: int | None = None,
    timeout_s: float | None = None,
) -> None:
    """Resume a failed/cancelled 3D workshop turn using its preserved work directory and CLI resumeId."""
    spec = raw_ctx["retrySpec"]
    work_dir = store.resolve(raw_ctx["workDir"]) if raw_ctx.get("workDir") else (agent_cli._turn_dir(store, turn_id) / "work")
    work_dir.mkdir(parents=True, exist_ok=True)
    _spawn_refine_turn_worker(
        store,
        turn_id=turn_id,
        cancel_ev=cancel_ev,
        work_dir=work_dir,
        asset_id=spec.get("assetId"),
        instruction=str(spec.get("instruction") or ""),
        parts=list(spec.get("parts") or []),
        snips=[],
        reference_image_base64=None,
        attachments=list(spec.get("attachments") or []),
        job_id=spec.get("jobId"),
        mcp_port=mcp_port,
        cli_name=spec.get("cli") or raw_ctx.get("cli"),
        timeout_s=timeout_s,
        resume_id=raw_ctx.get("resumeId"),
        is_retry=True,
        budget=spec.get("budget") if isinstance(spec.get("budget"), dict) else None,
    )
