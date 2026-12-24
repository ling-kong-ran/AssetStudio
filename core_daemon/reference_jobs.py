"""Background jobs that model from one concept picture (`model_3d` actions concept_views, concept_status, concept_approve).

An image model draws the concept as front, right and top views. A job stops there for a person to look at them, and after the
approval the views are reconstructed on this machine. One job runs at a time.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from . import shared_files
from .i18n import current_locale, tr, use_locale
from .image_limits import MAX_PIXELS, MAX_SIDE
from .store import Problem, Store
from .workflow.types import Cancelled

_RUN_LOCK = threading.Lock()
_JOB_ID_RE = re.compile(r"r3d_[a-f0-9]{12}")
_MEDIA_RE = re.compile(r"[A-Za-z0-9._-]{3,96}\.(png|jpg|jpeg|webp)")
ACTIVE_STAGES = ("queued", "preparing", "generating")  # besides them: review, completed, failed
CONCEPT_VIEWS = ("front", "right", "top", "back", "left", "bottom")


def _jobs_root(store: Store) -> Path:
    root = store.root / "reference3d_jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _job_dir(store: Store, job_id: str) -> Path:
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        raise Problem(400, tr("无效的任务编号"))
    return _jobs_root(store) / job_id


def _write(store: Store, job: dict[str, Any]) -> dict[str, Any]:
    # MCP can be polling the previous version on Windows. Reuse the bounded
    # atomic replace retry instead of failing the entire reconstruction.
    from .production import _atomic_write_json

    job["updatedAt"] = time.time()
    _atomic_write_json(_job_dir(store, job["id"]) / "job.json", job)
    return job


def _claim(jd: Path) -> sqlite3.Connection:
    """The job, for whoever works on it: nobody else gets it until the lease is closed."""
    if not jd.is_dir():
        raise Problem(404, tr("未找到该建模任务"))
    lease = shared_files.lease(jd)
    if lease is None:
        raise Problem(409, tr("该任务正在处理，请稍后重试"))
    return lease


def _read(jd: Path) -> dict[str, Any]:
    try:
        return json.loads(shared_files.read_text(jd / "job.json"))
    except FileNotFoundError as exc:
        raise Problem(404, tr("未找到该建模任务")) from exc


def _reconcile(store: Store, job: dict[str, Any]) -> dict[str, Any]:
    if job.get("stage") not in ACTIVE_STAGES:
        return job
    jd = _job_dir(store, job["id"])
    try:
        with closing(_claim(jd)):
            job = _read(jd)  # a worker might have finished just before we took the lease
            if job["stage"] in ("queued", "generating") and job.get("viewPaths"):
                # Keep a costly, already reviewed set of views through a daemon restart. Never
                # publish again in the background without a fresh explicit approval.
                job.update(stage="review", approvedAt=None)
                warning = tr("服务重启中断了建模，已保留视图。请核对后重新确认。")
                if warning not in job.setdefault("conceptWarnings", []):
                    job["conceptWarnings"].append(warning)
                _write(store, job)
            elif job["stage"] in ACTIVE_STAGES:
                job.update(stage="failed", finishedAt=time.time(), error=tr("服务重启，任务已中断，请重新提交"))
                _write(store, job)
    except Problem as exc:
        if exc.status != 409:
            raise
    return job


def get_job(store: Store, job_id: str) -> dict[str, Any]:
    return _reconcile(store, _read(_job_dir(store, job_id)))


def _load_image(src: Path) -> Image.Image:
    from .local_reconstruction import local_file

    src = local_file(src, image=True)
    try:
        with Image.open(src, formats=("PNG", "JPEG", "WEBP")) as source:
            if source.width * source.height > MAX_PIXELS:
                raise Problem(413, tr("参考图过大：最多 {side} × {side} 像素", side=MAX_SIDE))
            if min(source.size) < 16:
                raise Problem(422, tr("参考图太小：至少需要 {min_size} 像素", min_size=16))
            im = ImageOps.exif_transpose(source)
    except (OSError, Image.DecompressionBombError, ValueError) as exc:
        raise Problem(422, tr("无法读取参考图（支持 PNG / JPG / WebP）")) from exc
    return im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")


def _launch(store: Store, job: dict[str, Any], lease: sqlite3.Connection, run_async: bool) -> dict[str, Any]:
    from . import projects

    locale = current_locale()
    ctx = projects.copy_project_context(store)

    def worker() -> None:
        with use_locale(locale), closing(lease):
            _run_locked(store, job["id"])

    try:
        _write(store, job)
        if run_async:
            threading.Thread(target=ctx.run, args=(worker,), name=f"reference3d-{job['id']}", daemon=True).start()
            return job
        ctx.run(worker)
        return get_job(store, job["id"])
    except BaseException:
        lease.close()
        raise


def _prepare_views(store: Store, job: dict[str, Any], jd: Path) -> None:
    from .concept_views import prepare_concept

    job["startedAt"] = time.time()
    _write(store, job)
    params = job.get("params") or {}

    result = prepare_concept(store, store.resolve(job["sourcePath"]), jd, job, lambda: _write(store, job),
                             target_length=params.get("targetLength"))
    views = result["views"]
    if not set(CONCEPT_VIEWS[:3]).issubset(views):
        raise RuntimeError(tr("缺少正视、右视或俯视图，请检查概念图"))
    paths: dict[str, str] = {}
    for key in CONCEPT_VIEWS:
        if key not in views:
            continue
        path = Path(views[key]).resolve()
        if path.parent != jd or not _MEDIA_RE.fullmatch(path.name) or not path.is_file():
            raise RuntimeError(tr("无法读取生成视图 {key}", key=key))
        paths[key] = str(path)
    sheet = Path(result["sheetPath"]).resolve()
    if sheet.parent != jd or not _MEDIA_RE.fullmatch(sheet.name) or not sheet.is_file():
        raise RuntimeError(tr("无法读取多视图预览图"))
    job.update(stage="review", parts=result.get("parts") or [],
               conceptWarnings=result.get("warnings") or [], viewPaths=paths,
               referencePath=str(sheet))
    _write(store, job)


def start_concept(store: Store, *, source_path: Path, name: str | None = None, target_length: float | None = None,
                  run_async: bool = False, platform: str | None = None, category: str | None = None,
                  material_plan: dict[str, Any] | None = None) -> dict[str, Any]:
    """Copy the source before returning. Preparation always stops at review."""
    from . import turnaround_draw
    from .concept_views import nobody
    from .deliver import resolve_budget
    from .local_reconstruction import checked_material_plan
    checked_material_plan(material_plan)  # needed after the review; asked for before a picture is drawn
    budget = resolve_budget(category, platform) if (category is not None or platform is not None) else None
    if target_length is not None and (type(target_length) not in (float, int) or not .001 <= target_length <= 10000):
        raise Problem(422, tr("target_length 需为 0.001 到 10000 米"))
    source_path = Path(source_path)
    image, name = _load_image(source_path), name or source_path.stem
    turnaround_draw.require(store, nobody)
    job_id = f"r3d_{uuid.uuid4().hex[:12]}"
    jd = _job_dir(store, job_id)
    jd.mkdir(parents=True)
    src = jd / "concept_source.png"
    image.save(src)
    job = {
        "id": job_id, "name": name.strip()[:60] or tr("概念模型 {time}", time=time.strftime('%m-%d %H:%M')),
        "stage": "preparing", "createdAt": time.time(), "referencePath": str(src), "sourcePath": str(src),
        "params": {"targetLength": target_length, "budget": budget, "materialPlan": material_plan},
    }
    from . import projects
    projects.record_item(store, "reference_job", job_id)
    return _launch(store, job, _claim(jd), run_async)


def rerun_concept(store: Store, job_id: str, *, run_async: bool = False) -> dict[str, Any]:
    """Go on with a failed concept job. Views it already has go back to review instead of being drawn again."""
    from . import turnaround_draw
    from .concept_views import nobody, sheet_of

    get_job(store, job_id)  # settles a job that a restart interrupted
    lease = _claim(_job_dir(store, job_id))
    try:
        job = _read(_job_dir(store, job_id))
        if job["stage"] != "failed":
            raise Problem(409, tr("仅失败的概念图任务可以重新运行"))
        job.update(error=None, errorCode=None, finishedAt=None)
        if job.get("viewPaths"):
            job.update(stage="review", approvedAt=None)
            _write(store, job)
            lease.close()
            return job
        if not sheet_of(_job_dir(store, job_id)).is_file():
            turnaround_draw.require(store, nobody)
        job["stage"] = "preparing"
    except BaseException:
        lease.close()
        raise
    return _launch(store, job, lease, run_async)


def approve_concept(store: Store, job_id: str, replacements: dict[str, str | Path | Image.Image] | None = None,
                    *, run_async: bool = False) -> dict[str, Any]:
    """Accept one review revision exactly once, with optional per-view edits."""
    jd = _job_dir(store, job_id)
    lease = _claim(jd)
    try:
        job = _read(jd)
        if job["stage"] != "review":
            raise Problem(409, tr("仅待确认的概念图任务可以提交"))
        replacements = replacements or {}
        if not isinstance(replacements, dict) or set(replacements).difference(job["viewPaths"]):
            raise Problem(422, tr("只能替换该任务已有的视图"))
        if replacements:
            from .concept_views import make_sheet

            views = {k: str(store.resolve(v)) for k, v in job["viewPaths"].items()}
            for key, replacement in replacements.items():
                im = replacement if isinstance(replacement, Image.Image) else _load_image(Path(replacement))
                edited = jd / f"edited_{key}.png"
                im.save(edited)
                views[key] = str(edited)
            sheet = jd / "edited_sheet.png"
            make_sheet(store.resolve(job["sourcePath"]), views, sheet)
            job.update(viewPaths=views, referencePath=str(sheet))
        edits = list(dict.fromkeys([*job.get("editedViews", []), *replacements]))
        job.update(stage="queued", editedViews=edits, approvedAt=time.time())
    except BaseException:
        lease.close()
        raise
    return _launch(store, job, lease, run_async)


def _build(store: Store, job: dict[str, Any]) -> None:
    from .local_reconstruction import reconstruct

    job.update(stage="generating", startedAt=time.time())
    _write(store, job)
    inputs = {"edited_views": job["editedViews"]} if job.get("editedViews") else {}
    result = reconstruct(
        store,
        views={k: str(store.resolve(v)) for k, v in job["viewPaths"].items()},
        concept=True,
        name=job["name"],
        target_length=job["params"].get("targetLength"),
        material_plan=job["params"].get("materialPlan"),
        **inputs,
    )
    budget = job["params"].get("budget")
    if budget:
        stats = result["stats"]
        stats["budgetMet"] = stats["triangles"] <= budget["maxTriangles"]
        if not stats["budgetMet"]:
            result["warnings"].append(tr("网格超出 {platform} 中型道具预算 {n} 三角面。", platform=budget['platform'], n=budget['maxTriangles']))
    # Never promote construction-view agreement to a fidelity or overall score.
    job.update(
        stage="completed", finishedAt=time.time(), assetId=result["asset"]["id"], path=str(result["path"]),
        stats=result["stats"], warnings=result.get("warnings") or [], audit=result.get("audit"),
        parts=result.get("parts", job.get("parts", [])),
    )
    _write(store, job)


def _run_locked(store: Store, job_id: str) -> None:
    jd = _job_dir(store, job_id)
    with _RUN_LOCK:
        job = _read(jd)
        try:
            if job["stage"] == "preparing":
                _prepare_views(store, job, jd)
                return
            if not job.get("approvedAt"):
                raise RuntimeError(tr("请先确认建模视图"))
            _build(store, job)
        except Exception as exc:  # whoever asks for the job reads the message; the job stays inspectable
            job.update(stage="failed", finishedAt=time.time(), error=str(exc), errorCode=getattr(exc, "code", None))
            _write(store, job)
        except Cancelled as stop:  # of the run that asked for the job
            job.update(stage="failed", finishedAt=time.time(), error=str(stop) or tr("任务已取消"), errorCode="TURN_CANCELLED")
            _write(store, job)
            raise
