"""Single-concept jobs as the model workshop lists them, and the agent sessions that take one up again.

A single-concept job (`sa_...`, `single_asset.py`) is worked on by whoever started it over MCP. When it stopped before it was
delivered, the workshop's task list offers to go on with it: `retry_job` writes a record of that attempt to
`<library>/agent_model_jobs/<id>/job.json` (`am_...`) and runs a session of the person's agent program in the same folder.
At most as many of these sessions as the settings allow (`together.agents`) run at a time; the others wait.
"""
from __future__ import annotations

import functools
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from PIL import Image

from . import ai, damaged_files, live_turns, projects, shared_files
from .const import const
from .i18n import current_locale, tr, use_locale
from .store import Problem, Store
from .triangle_budget import budget_text

_TURN = threading.Condition()
_WORKING: set[str] = set()  # the jobs whose agent works now
_STATE_LOCK = threading.Lock()
_LIVE: set[str] = set()
_CANCELLED: set[str] = set()
_AT_WORK: set[str] = set()  # a program of these jobs may be running

_JOB_ID_RE = re.compile(r"am_[a-f0-9]{12}")
_SINGLE_JOB_ID_RE = re.compile(r"sa_[a-f0-9]{20}")
_MEDIA_RE = re.compile(r"[A-Za-z0-9._-]{3,96}\.(png|jpg|jpeg|webp)")
_SINGLE_CHECK_MEDIA_RE = re.compile(r"v(\d+)__check\.jpg")

ACTIVE_STAGES = ("queued", "launching", "modeling")  # the others are completed, failed and cancelled


# ---------------------------------------------------------------------------
# Paths and records
# ---------------------------------------------------------------------------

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
    """Save the job. Its folder is made once, by whoever starts it: a job deleted meanwhile must not come back."""
    job["updatedAt"] = round(time.time(), 3)
    try:
        shared_files.write_text(_job_dir(store, job["id"]) / "job.json", json.dumps(job, ensure_ascii=False, indent=2))
    except FileNotFoundError as exc:
        raise Problem(404, tr("未找到该建模任务")) from exc
    return job


def _read_raw(store: Store, job_id: str) -> dict[str, Any] | None:
    p = _job_dir(store, job_id) / "job.json"
    if not p.is_file():
        return None
    return json.loads(shared_files.read_text(p))


def _owning_turn_finished(store: Store, turn_id: Any) -> bool:
    """Return True when a job's owning local Agent CLI turn is no longer running."""
    tid = str(turn_id or "").strip()
    if not tid:
        return False
    snap = live_turns.get(tid, store=store)
    if snap is None:
        return True
    return str(snap.get("status") or "") != "running"


def _is_single_asset_lock_live(folder: Path) -> bool:
    """True when `single_asset._editing` holds an active lock owned by a live process."""
    lock = folder / "active"
    try:
        pid = int(lock.read_text("ascii"))
    except FileNotFoundError:
        return False
    except ValueError:
        return True  # somebody is taking it right now
    from .component_sheets import _owner_exited

    return not _owner_exited(pid)


def _reconcile(store: Store, job: dict[str, Any]) -> dict[str, Any]:
    """An attempt whose thread ended with the app has failed."""
    with _STATE_LOCK:
        if job.get("stage") in ACTIVE_STAGES and job.get("id") not in _LIVE:
            job["stage"] = "failed"
            job["error"] = job.get("error") or tr("服务重启，任务已中断，请重新发起")
            job["message"] = tr("任务已中断")
            _write(store, job)
    return job


def _decorate_job(job: dict[str, Any], store: Store | None = None) -> dict[str, Any]:
    out = dict(job)
    jid = out["id"]
    inp = dict(out.get("input") or {})
    ref_file = inp.get("referenceFile")
    if ref_file:
        inp["referenceUrl"] = _media_url(jid, str(ref_file))
    out["input"] = inp
    if store is not None:
        out["hasLog"] = (_job_dir(store, jid) / "agent.log").is_file()
    else:
        out["hasLog"] = bool((out.get("agent") or {}).get("log"))
    return out


def _single_assets_root(store: Store) -> Path:
    return store.exports / "single_assets"


def _waiting_for(store, state, undrawn=None):
    from . import single_asset, turnaround_draw

    return single_asset.waiting_for(state, undrawn or (lambda: turnaround_draw.missing(store)))


def _decorate_single_asset_job(store: Store, folder: Path, raw: dict[str, Any], undrawn=None) -> dict[str, Any]:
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
            stage = "failed" if (time.time() - mtime) > const("wait.outside_agent") else "modeling"
        progress = min(90, 20 + 25 * len(revs))

    rounds_out: list[dict[str, Any]] = []
    best_mean = 0.0
    best_ready = False
    for r in revs:
        rev_no = int(r.get("revision") or len(rounds_out) + 1)
        chk = r.get("check") or {}
        ta = chk.get("turnaround") or {}
        views_map = ta.get("views") or {}
        mean_m = float(ta.get("meanMatch") or 0.0)
        ready = bool(ta.get("ready"))
        if ready or mean_m >= best_mean:
            best_mean = mean_m
            best_ready = ready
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
        "hasLog": False,
        "input": {
            "referenceFile": "concept.png",
            "referenceUrl": _media_url(jid, "concept.png") if (folder / "concept.png").is_file() else None,
        },
        "stage": stage,
        "progress": progress,
        "message": msg,
        "agent": {"cli": "mcp", "log": "", "startedAt": created},
        "rounds": rounds_out,
        "passed": best_ready or stage == "completed",
        "assetId": asset_id,
        "deliverables": deliverables,
        "error": (_waiting_for(store, raw, undrawn) or tr("外部 MCP 会话超时未更新，任务已中断")) if stage == "failed" else None,
    }


def get_job(store: Store, job_id: str) -> dict[str, Any]:
    if _SINGLE_JOB_ID_RE.fullmatch(job_id or ""):
        folder = _single_assets_root(store) / job_id
        jf = folder / "job.json"
        if not jf.is_file():
            raise Problem(404, tr("未找到该建模任务"))
        return _decorate_single_asset_job(store, folder, json.loads(shared_files.read_text(jf)))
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
        from . import turnaround_draw

        undrawn = functools.cache(lambda: turnaround_draw.missing(store))
        for d in sa_root.iterdir():
            f = d / "job.json"
            if d.is_dir() and _SINGLE_JOB_ID_RE.fullmatch(d.name) and f.is_file():
                raw_sa = damaged_files.read(store, f)
                if raw_sa is None:
                    continue
                try:
                    jobs.append(_decorate_single_asset_job(store, d, raw_sa, undrawn))
                except (KeyError, TypeError) as exc:  # not a record this version writes
                    damaged_files.skipped(store, f, exc)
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
# The session of the agent program
# ---------------------------------------------------------------------------

def _single_instruction(store, job, directory):
    from .single_asset import create, reopen
    budget = job["input"].get("budget")
    budget_line = budget_text(budget)
    create_params: dict[str, Any] = {
        "reference": str(directory / job["input"]["referenceFile"]),
        "quality": job["singleQuality"],
        **({"usage": budget_line, "triangle_budget": budget["maxTriangles"]} if budget_line else {}),
    }
    if not job.get("singleAssetId") or not reopen(store, job["singleAssetId"]):
        job["singleAssetId"] = create(store, create_params, job["name"])["id"]
    return (f'Claim the job via AssetStudio MCP model_3d(action="asset_status", job_id="{job["singleAssetId"]}") '
            'and follow its suggestedStep: a job taken up again keeps its drawings and revisions. '
            'While turnaround.status is needed, inspect conceptPath and decide yourself how to complete missing/invalid views: '
            'if 1 concept image -> generate full 4-view turnaround; '
            'if 3-view sheet -> preserve the 3 views and generate only the missing view via params.images; '
            'if 4-view sheet fails consistency/layout checks -> regenerate a clean 4-view sheet. '
            'Use asset_views(generate=true) or any image tool/MCP you have. '
            'Nothing is modelled without the drawings. If neither AssetStudio nor you can draw them, stop and say that '
            'an image channel in AI Channels or four drawings from the user are needed. '
            'Follow conceptPath on any conflict.'
            + (f" {budget_line}" if budget_line else ""))


def _single_shortfall(store, state):
    """Why a single-concept job delivered nothing, as a headline and what the person can do, or None."""
    told = _waiting_for(store, state)
    if state["turnaround"]["status"] == "ready" and not state["awaitsReview"] and (missed := _missed_bar(state)):
        return missed[0], "\n\n".join(filter(None, (missed[1], told)))
    return (tr("任务已中断"), told) if told else None


def _missed_bar(state):
    """What every revision falls short of, as a headline and the way on, or None."""
    if stuck := state["jointsOnlyRevisions"]:
        return (tr("活动部件的关节检查未通过，没有交付"),
                tr("第 {revision} 版只差关节：部件在声明范围内会撞到别的部件，或要求可动的任务没有声明活动关节。可以在单图进度面板里查看姿态图，确认后按无碰撞范围交付。", revision=stuck[-1]))
    rows = [r["check"]["turnaround"] for r in state["revisions"] if r["revision"] not in state["staleRevisions"]]
    if not rows or any(r["ready"] for r in rows):
        return None
    match, view = max(min((r["views"][v]["match"], v) for v in r["trustedViews"]) for r in rows)
    name = {"front": tr("正视"), "side": tr("右视"), "back": tr("背视"), "top": tr("顶视")}[view]
    return (tr("模型未达到交付标准，没有交付"),
            tr("最接近的一版{name}图重合率 {match}%，交付要求每个可信视图不低于 90%。各版模型保留在单图进度面板里，可以打开查看，也可以在那里确认按某一版交付。", name=name, match=match))


def _single_result(store, job, broke=None):
    """Finish the task of a single-concept job from what the job holds. `broke`: the agent program itself failed, as a
    headline and its own words. They come first, for what the job lacks may only follow from that."""
    from .single_asset import run
    state = run(store, "asset_status", job["singleAssetId"], {})
    if state["stage"] != "completed":
        lacks = _single_shortfall(store, state)
        if not (broke or lacks):
            return False
        message = (broke or lacks)[0]
        job.update(stage="failed", message=message, error="\n\n".join(text for _, text in filter(None, (broke, lacks))))
        _write(store, job)
        return True
    delivery = state["delivery"]
    job.update(stage="completed", progress=100, assetId=delivery["asset"]["id"], error=None,
               message=tr("单图模型已交付。原图回投用于自检，遮挡面为推断。"),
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


@contextmanager
def _turn(job_id: str) -> Iterator[None]:
    """Waits until fewer jobs are at work than the settings allow, or this one is cancelled: the agent of each and its Blender take
    about 2.5 GB of memory (`workers_for`)."""
    from .workflow.runtime import total_memory_gb, workers_for

    with _TURN:
        while len(_WORKING) >= workers_for(total_memory_gb()) and not _is_cancelled(job_id):
            _TURN.wait(1)  # the settings may change meanwhile
        _WORKING.add(job_id)
    try:
        yield
    finally:
        with _TURN:
            _WORKING.discard(job_id)
            _TURN.notify_all()


def launch(store: Store, job_id: str, *, cli_name: str) -> dict[str, Any]:
    """Run the external agent CLI for `job_id`, once it is its turn."""
    stopped = functools.partial(_is_cancelled, job_id)

    def gave_up(headline: str, error: str) -> None:
        cur = _read_raw(store, job_id)
        if cur is not None and cur.get("stage") not in ("completed", "cancelled"):
            cur.update(stage="failed", error=error, message=headline)
            _write(store, cur)

    with _turn(job_id):
        try:
            job = _read_raw(store, job_id)
            if job is None or stopped():
                return job or {"id": job_id, "stage": "cancelled"}

            _AT_WORK.add(job_id)
            jd = _job_dir(store, job_id)
            log_path = jd / "agent.log"
            broke = timed_out = False
            ended = tr("agent 提前退出"), tr("agent 提前退出（退出码 {rc}）", rc=0)
            try:
                ai.who(ai.Outside(store, program=cli_name)).need("agent")
                instruction = _single_instruction(store, job, jd)
                job["stage"] = "launching"
                job["progress"] = max(int(job.get("progress") or 0), 5)
                job["message"] = tr("{cli_name} 已启动，等待领取任务…", cli_name=cli_name)
                job["agent"] = {"cli": cli_name, "log": log_path.name, "startedAt": round(time.time(), 3)}
                _write(store, job)
                ai.run_session(
                    ai.Outside(store, stopped=stopped, program=cli_name), "\n".join([instruction, *projects.agent_lines(store)]), jd,
                    scope="model_3d", native_skills=True, log=log_path)
            except Problem as exc:
                if exc.code == "AGENT_TIMEOUT":
                    timed_out = True
                    ended = tr("agent 运行超时"), str(exc)
                elif exc.code == "AGENT_FAILED":
                    broke, ended = True, (tr("agent 提前退出"), str(exc))
                elif exc.code != "TURN_CANCELLED":
                    gave_up(tr("启动 agent 失败"), str(exc))
            except Exception as exc:
                gave_up(tr("运行 agent 异常"), tr("运行 {cli_name} 命令行异常：{exc}", cli_name=cli_name, exc=exc))

            # The program has ended: what the job holds by now says how
            cur = _read_raw(store, job_id)
            if cur is None:
                return {"id": job_id, "stage": "cancelled"}
            if stopped():
                if cur.get("stage") not in ("completed", "failed", "cancelled"):
                    cur["stage"] = "cancelled"
                    cur["message"] = tr("任务已取消")
                    _write(store, cur)
                return _decorate_job(cur)

            if tail := _tail_log(log_path, 40):
                ended = ended[0], tr("{reason}\n--- 日志尾部 ---\n{tail}", reason=ended[1], tail=tail)
            if cur.get("singleAssetId") and cur.get("stage") == "launching":
                if _single_result(store, cur, ended if timed_out or broke else None):
                    return _decorate_job(cur)
            if cur.get("stage") not in ("completed", "failed", "cancelled"):
                cur["stage"] = "failed"
                cur["message"], cur["error"] = ended
                _write(store, cur)
            return _decorate_job(cur)
        except Problem:
            if _read_raw(store, job_id) is not None:
                raise
            return {"id": job_id, "stage": "cancelled"}  # deleted while its agent was being stopped
        finally:
            with _STATE_LOCK:
                _LIVE.discard(job_id)
                _AT_WORK.discard(job_id)
                _CANCELLED.discard(job_id)


def _is_cancelled(job_id: str) -> bool:
    with _STATE_LOCK:
        return job_id in _CANCELLED


# ---------------------------------------------------------------------------
# Public job lifecycle (UI / HTTP)
# ---------------------------------------------------------------------------

def _launch_in_locale(locale: str, **kwargs: Any) -> dict[str, Any]:
    """The agent thread outlives the request: its job messages keep the requester's language."""
    with use_locale(locale):
        return launch(**kwargs)


def start_job(
    store: Store,
    *,
    ref_image_path: Path,
    single_quality: str,
    name: str,
    cli: str | None = None,
    run_async: bool = True,
    budget: dict[str, Any] | None = None,
    single_asset_id: str | None = None,
) -> dict[str, Any]:
    """Record an attempt and start its session. `single_asset_id` is an unfinished single-concept job to go on with instead of
    starting a new one."""
    job_id = f"am_{uuid.uuid4().hex[:12]}"
    jd = _job_dir(store, job_id)
    jd.mkdir(parents=True, exist_ok=True)
    ref_dst = jd / "reference.png"
    try:
        with Image.open(ref_image_path) as im:
            im.load()
            im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").save(ref_dst)
        cli_name = ai.who(ai.Outside(store, program=cli)).need("agent").id
    except BaseException:
        shutil.rmtree(jd, ignore_errors=True)
        raise

    now = round(time.time(), 3)
    job: dict[str, Any] = {
        "id": job_id,
        "name": name,
        "createdAt": now,
        "updatedAt": now,
        "singleQuality": single_quality,
        **({"singleAssetId": single_asset_id} if single_asset_id else {}),
        "input": {
            "referenceFile": ref_dst.name,
            **({"budget": budget} if budget else {}),
        },
        "stage": "queued",
        "progress": 0,
        "message": tr("已排队，等待启动 {cli_name} 命令行…", cli_name=cli_name),
        "agent": {
            "cli": cli_name,
            "log": "agent.log",
            "startedAt": 0,
        },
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
            },
            daemon=True,
            name=f"agent-model-{job_id}",
        )
        t.start()
        return _decorate_job(job)

    return launch(store, job_id, cli_name=cli_name)


def _refuse_running(store: Store, single_id: str) -> None:
    """Two agents must not work on the same single-concept job."""
    running = _is_single_asset_lock_live(_single_assets_root(store) / single_id)
    for f in _jobs_root(store).glob("am_*/job.json"):
        row = damaged_files.read(store, f)
        running = running or bool(row and row.get("singleAssetId") == single_id
                                  and _reconcile(store, row)["stage"] in ACTIVE_STAGES)
    if running:
        raise Problem(409, tr("该建模任务仍在运行中"))


def retry_job(store: Store, job_id: str, *, run_async: bool = True) -> dict[str, Any]:
    """Go on with a single-concept job (`sa_...`) or with what an earlier attempt (`am_...`) worked on, with the same picture and
    budget. An unfinished job keeps its drawings and revisions, a finished one starts again from the picture."""
    job = get_job(store, job_id)
    if job["stage"] in ACTIVE_STAGES:
        raise Problem(409, tr("该建模任务仍在运行中"))
    if _SINGLE_JOB_ID_RE.fullmatch(job_id):
        single_id, folder = job_id, _single_assets_root(store) / job_id
        record = json.loads(shared_files.read_text(folder / "job.json"))
        reference, quality, cli = folder / "concept.png", record["quality"], None
        budget = {"maxTriangles": record["triangleBudget"]}
    else:
        single_id, folder = job.get("singleAssetId"), _job_dir(store, job_id)
        if single_id and not (_single_assets_root(store) / single_id / "job.json").is_file():
            single_id = None  # deleted: the job starts again
        reference, quality, cli = folder / job["input"]["referenceFile"], job["singleQuality"], job["agent"]["cli"]
        budget = job["input"].get("budget")
    if single_id:
        _refuse_running(store, single_id)
    if not reference.is_file():
        raise Problem(404, tr("原任务参考图已丢失，请重新上传参考图建模"))
    return start_job(store, ref_image_path=reference, single_quality=quality, name=job["name"], cli=cli, run_async=run_async,
                     budget=budget, single_asset_id=single_id)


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
    with _STATE_LOCK:
        _CANCELLED.add(job_id)
    until = time.monotonic() + 5
    while job_id in _AT_WORK and time.monotonic() < until:  # its programs still write into the folder until they have ended
        time.sleep(0.05)
    _delete_job_dir(store, jd)
    return {"ok": True, "deleted": job_id}


def cancel_job(store: Store, job_id: str) -> dict[str, Any]:
    """Stop the session of an attempt. A single-concept job has none of its own."""
    if _SINGLE_JOB_ID_RE.fullmatch(job_id or ""):
        return get_job(store, job_id)
    raw = _read_raw(store, job_id)
    if raw is None:
        raise Problem(404, tr("未找到该建模任务"))
    with _STATE_LOCK:
        _CANCELLED.add(job_id)  # the session of its agent ends, with everything it started
        cur = _read_raw(store, job_id)
        if cur is not None and cur.get("stage") not in ("completed", "failed", "cancelled"):
            cur["stage"] = "cancelled"
            cur["message"] = tr("任务已取消")
            _write(store, cur)
            return _decorate_job(cur, store)
    return _decorate_job(raw, store)
