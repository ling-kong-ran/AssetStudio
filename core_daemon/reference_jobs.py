"""Background jobs for the studio UI's "4-view reference -> 3D" panel.

Jobs first run the local MCP reference check. "local" and its compatibility alias "auto" reconstruct
from the three orthographic views on this machine. Their overlap measures input consistency only.
The two opt-in remote routes instead generate from the iso panel, then align the GLB in Blender:

- method "tripo_web": the iso panel goes to Tripo Studio's website, driven by the desktop app
  (desktop/webProviderDriver.cjs, claimed as a `provider.automate` command); spends the user's web
  account credits. The desktop app must be running and signed in to Tripo.
- method "tripo": the iso panel goes to the Tripo API (core_daemon.tripo_client); spends API credits.

Images the UI shows are copied into the job folder. One job runs at a time.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import re
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from . import damaged_files, shared_files
from .i18n import current_locale, tr, use_locale
from .image_limits import MAX_PIXELS, MAX_SIDE
from .store import Problem, Store

_RUN_LOCK = threading.Lock()
_JOB_ID_RE = re.compile(r"r3d_[a-f0-9]{12}")
_MEDIA_RE = re.compile(r"[A-Za-z0-9._-]{3,96}\.(png|jpg|jpeg|webp)")
ACTIVE_STAGES = ("queued", "preparing", "checking", "generating", "building")
STAGES = (*ACTIVE_STAGES, "review", "completed", "failed")
METHODS = ("local", "auto", "tripo_web", "tripo")
CONCEPT_VIEWS = ("front", "right", "top", "back", "left", "bottom")
# how long a web generation may sit unclaimed before the desktop app counts as absent; longer while the
# desktop is busy with another web generation (it takes one at a time)
WEB_CLAIM_WAIT_S = 45.0
WEB_TOTAL_WAIT_S = 1800.0


def _jobs_root(store: Store) -> Path:
    root = store.root / "reference3d_jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _job_dir(store: Store, job_id: str) -> Path:
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        raise Problem(400, tr("无效的任务编号"))
    return _jobs_root(store) / job_id


def _media_url(job_id: str, filename: str) -> str:
    return f"/production/reference3d/media/{job_id}/{filename}"


def _write(store: Store, job: dict[str, Any]) -> dict[str, Any]:
    # MCP can be polling the previous version on Windows. Reuse the bounded
    # atomic replace retry instead of failing the entire reconstruction.
    from .production import _atomic_write_json

    job["updatedAt"] = time.time()
    _atomic_write_json(_job_dir(store, job["id"]) / "job.json", job)
    return job


def _claim(jd: Path) -> sqlite3.Connection:
    """Process-wide lease per job. Closing it (even by a crash) releases the OS lock.

    MCP and the desktop daemon may be different processes. A separate, empty DB keeps
    the model library writable even while the job is running for several minutes.
    """
    if not jd.is_dir():
        raise Problem(404, tr("未找到该建模任务"))
    lease = sqlite3.connect(jd / ".lease.sqlite", timeout=0, check_same_thread=False)
    try:
        lease.execute("BEGIN IMMEDIATE")
    except sqlite3.Error as exc:
        lease.close()
        if getattr(exc, "sqlite_errorcode", None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise Problem(409, tr("该任务正在处理，请稍后重试")) from exc
        raise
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
            if job["stage"] in ("queued", "generating") and job.get("kind") == "concept" and job.get("viewPaths"):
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


def list_jobs(store: Store, limit: int = 30, *, project: str | None = None) -> list[dict[str, Any]]:
    from . import projects

    jobs = []
    for d in _jobs_root(store).iterdir():
        f = d / "job.json"
        if d.is_dir() and _JOB_ID_RE.fullmatch(d.name) and f.is_file():
            raw = damaged_files.read(store, f)
            if raw is None:
                continue
            jobs.append(_reconcile(store, raw))
    jobs = projects.filter_items(store, "reference_job", jobs, project=project)
    jobs.sort(key=lambda j: (j.get("stage") in ("review", "preparing"), float(j.get("createdAt") or 0)),
              reverse=True)
    return jobs[: max(1, int(limit))]


def get_media_path(store: Store, job_id: str, filename: str) -> Path:
    if not _MEDIA_RE.fullmatch(filename or ""):
        raise Problem(400, tr("无效的媒体文件路径"))
    base = _job_dir(store, job_id).resolve()
    target = (base / filename).resolve()
    if base not in target.parents or not target.is_file():
        raise Problem(404, tr("图片尚未生成或不存在"))
    return target


def delete_job(store: Store, job_id: str) -> dict[str, Any]:
    jd = _job_dir(store, job_id)
    get_job(store, job_id)
    with closing(_claim(jd)):
        (jd / "job.json").unlink()
    shutil.rmtree(jd, ignore_errors=True)
    from . import projects
    projects.remove_item(store, "reference_job", job_id)
    return {"ok": True, "deleted": job_id}


def _decode_image(image_base64: str, *, min_size: int = 128) -> Image.Image:
    raw = image_base64.partition(",")[2] if image_base64.strip().startswith("data:") else image_base64
    try:
        data = base64.b64decode(raw, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise Problem(422, tr("参考图不是有效的 base64 图片")) from exc
    if len(data) > 25 * 1024 * 1024:
        raise Problem(413, tr("参考图超过 25 MB"))
    return _load_image(io.BytesIO(data), min_size=min_size)


def _load_image(src: Path | io.BytesIO, *, min_size: int = 16) -> Image.Image:
    if isinstance(src, Path):
        from .local_reconstruction import local_file

        src = local_file(src, image=True)
    try:
        with Image.open(src, formats=("PNG", "JPEG", "WEBP")) as source:
            if source.width * source.height > MAX_PIXELS:
                raise Problem(413, tr("参考图过大：最多 {side} × {side} 像素", side=MAX_SIDE))
            if min(source.size) < min_size:
                raise Problem(422, tr("参考图太小：至少需要 {min_size} 像素", min_size=min_size))
            im = ImageOps.exif_transpose(source)
    except (OSError, Image.DecompressionBombError, ValueError) as exc:
        raise Problem(422, tr("无法读取参考图（支持 PNG / JPG / WebP）")) from exc
    return im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")


def _copy_media(src: str | None, job_dir: Path, name: str) -> str | None:
    if not src:
        return None
    sp = Path(src)
    if not sp.is_file():
        return None
    dst = job_dir / f"{name}{sp.suffix.lower() or '.png'}"
    shutil.copy2(sp, dst)
    return dst.name


def _call_model_3d(store: Store, action: str, params: dict[str, Any]) -> dict[str, Any]:
    from .mcp_compact import create_compact_mcp

    server = create_compact_mcp(store)

    async def _go() -> dict[str, Any]:
        res = await server.call_tool("model_3d", {"action": action, "params": params})
        blocks = res[0] if isinstance(res, tuple) else res
        return json.loads(blocks[0].text)

    return asyncio.run(_go())


def capabilities(store: Store) -> dict[str, Any]:
    """What the panel may offer. Never exposes the key itself."""
    from .tripo_client import resolve_settings

    t = resolve_settings(store)
    w = store.provider_worker()
    return {"defaultMethod": "local", "local": {"requiresNetwork": False, "resolution": 96},
            "tripo": {"configured": t["configured"], "model": t["model"], "baseUrl": t["baseUrl"]},
            "tripoWeb": {"desktopOnline": w["online"], "busy": w["busy"]}}


def _iso_input(ref_path: str, out_path: Path) -> Path:
    """The sheet's iso panel as the image-to-3D input: cropped to the object, cast shadow and backdrop
    replaced by white (a generator would otherwise model the floor shadow as geometry)."""
    import numpy as np
    from scipy import ndimage

    from .fidelity import load_reference_views

    rgb, mask = load_reference_views(ref_path)["iso"]
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0, 255)
    mask = np.asarray(mask, dtype=bool)
    if int(mask.sum()) < 64:
        raise RuntimeError(tr("参考图左上角的斜视图是空的，无法交给 Tripo 生成"))
    h, w = mask.shape
    grow = max(2, int(round(0.006 * max(h, w))))
    keep = ndimage.binary_dilation(mask, iterations=grow)
    alpha = ndimage.gaussian_filter(keep.astype(np.float32), 1.2)[..., None]
    img = rgb * alpha + 255.0 * (1.0 - alpha)
    ys, xs = np.nonzero(keep)
    pad = int(round(0.06 * max(xs.max() - xs.min(), ys.max() - ys.min())))
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + 1 + pad)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)
    im = Image.fromarray(img[y0:y1, x0:x1].astype(np.uint8))
    if min(im.size) < 512:  # Tripo needs >= 256 px; give it some margin
        f = 512.0 / min(im.size)
        im = im.resize((int(round(im.width * f)), int(round(im.height * f))), Image.LANCZOS)
    im.save(out_path)
    return out_path


def _generate_tripo(store: Store, job: dict[str, Any], ref: str, jd: Path) -> str:
    """Iso panel -> Tripo -> GLB in the job folder. Records progress and the task id on the job as it goes."""
    from .tripo_client import TripoClient, resolve_settings

    t = resolve_settings(store)
    client = TripoClient(t["apiKey"] or "", t["baseUrl"], t["model"])
    inp = _iso_input(ref, jd / "tripo_input.png")
    info: dict[str, Any] = {"model": client.model, "status": "uploading", "progress": 0, "input": inp.name}
    job["tripo"] = info
    _write(store, job)
    t0 = time.monotonic()
    token = client.upload_image(inp)
    info["taskId"] = client.create_image_task(token, texture_quality=job["params"].get("textureQuality", "standard"))
    info["status"] = "queued"
    _write(store, job)
    last = [0.0]

    def _progress(status: str, pct: int) -> None:
        info.update(status=status, progress=int(pct))
        if time.monotonic() - last[0] > 3.0 or status == "success":
            last[0] = time.monotonic()
            _write(store, job)

    task = client.wait_task(info["taskId"], timeout_s=900.0, on_progress=_progress)
    glb = client.download((task.get("output") or {})["model_url"], jd / "tripo.glb")
    info.update(status="downloaded", progress=100, creditsConsumed=task.get("credits_consumed"),
                seconds=round(time.monotonic() - t0, 1))
    _write(store, job)
    return str(glb)


def _generate_tripo_web(store: Store, job: dict[str, Any], ref: str, jd: Path,
                        sleep=time.sleep, clock=time.monotonic) -> str:
    """Iso panel -> Tripo Studio website, driven by the desktop app -> asset id of the GLB it archived.
    The desktop worker claims the `provider.automate` command, shows the Tripo window (where the user
    signs in if needed), generates, exports the GLB into the library and acknowledges with the asset."""
    inp = _iso_input(ref, jd / "tripo_input.png")
    cmd_id = f"{job['id']}_tripo_web"
    info: dict[str, Any] = {"via": "web", "status": "waiting_desktop", "input": inp.name, "commandId": cmd_id}
    job["tripo"] = info
    _write(store, job)
    store.submit(cmd_id, {"type": "provider.automate", "provider": "tripo", "prompt": "",
                          "imagePath": str(inp.resolve()), "showWindow": True, "timeoutMs": 900000})
    t0 = clock()
    claim_by = t0 + WEB_CLAIM_WAIT_S
    lost_at: float | None = None
    while True:
        st = store.job(cmd_id)
        status, now = st["status"], clock()
        if status == "queued":
            if store.provider_worker()["busy"]:
                claim_by = max(claim_by, now + WEB_CLAIM_WAIT_S)
            if now > claim_by or now - t0 > WEB_TOTAL_WAIT_S:
                if store.withdraw(cmd_id, tr("四视图任务已不再等待")):
                    raise RuntimeError(tr("没有连上 AssetStudio 桌面版：Tripo 网页版生成需要打开桌面版（或者桌面版正在跑别的网页生成）"))
                continue  # claimed in the meantime
        elif status == "dispatched":
            lost_at = None
            if info["status"] != "web_running":
                info["status"] = "web_running"
                _write(store, job)
        elif status == "succeeded":
            asset = ((st.get("result") or {}).get("asset") or {})
            if not asset.get("id"):
                raise RuntimeError(tr("桌面版报告生成完成，但没有返回模型"))
            info.update(status="downloaded", assetId=asset["id"], seconds=round(now - t0, 1))
            _write(store, job)
            return str(asset["id"])
        elif status == "failed":
            raise RuntimeError(str((st.get("result") or {}).get("error") or tr("Tripo 网页版生成失败"))[:300])
        elif status == "outcome_unknown":  # the desktop stopped renewing its lease: closed or crashed
            lost_at = lost_at or now
            if now - lost_at > 90:
                raise RuntimeError(tr("桌面版在生成过程中断开了；如果 Tripo 网页上已经生成，模型可能已经进了模型库"))
        if now - t0 > WEB_TOTAL_WAIT_S + 120:
            raise RuntimeError(tr("Tripo 网页版生成超时"))
        sleep(1.0)


def _view_scores(fid: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in (fid.get("perView") or {}).items():
        g = v.get("geometry") or {}
        out[k] = {
            "geometry": g.get("score"),
            "iou": g.get("iou"),
            "boundaryF": g.get("boundaryF"),
            "appearance": (v.get("appearance") or {}).get("score"),
            "structure": (v.get("structure") or {}).get("score"),
            "overall": v.get("overall"),
            "role": v.get("role"),
        }
    return out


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

    def record(asked, drawn):
        job["asked"] = asked
        _write(store, job)

    result = prepare_concept(store, store.resolve(job["sourcePath"]), jd, asked=job.get("asked"), record=record,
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
               referenceFile=sheet.name, referencePath=str(sheet))
    _write(store, job)


def start_concept(store: Store, *, source_path: Path, name: str | None = None, target_length: float | None = None,
                  run_async: bool = False, platform: str | None = None, category: str | None = None,
                  material_plan: dict[str, Any] | None = None) -> dict[str, Any]:
    """Copy the source before returning. Preparation always stops at review."""
    source_path = Path(source_path)
    return _start_concept(
        store, _load_image(source_path), name or source_path.stem, target_length, run_async,
        platform=platform, category=category, material_plan=material_plan,
    )


def start_concept_upload(store: Store, *, image_base64: str, name: str, target_length: float | None,
                         material_plan: dict[str, Any] | None = None) -> dict[str, Any]:
    return _start_concept(store, _decode_image(image_base64, min_size=16), name, target_length, True,
                          material_plan=material_plan)


def _start_concept(store: Store, image: Image.Image, name: str, target_length: float | None,
                   run_async: bool, platform: str | None = None, category: str | None = None,
                   material_plan: dict[str, Any] | None = None) -> dict[str, Any]:
    from . import turnaround_draw
    from .deliver import resolve_budget
    from .local_reconstruction import checked_material_plan
    checked_material_plan(material_plan)  # needed after the review; asked for before a picture is drawn
    budget = resolve_budget(category, platform) if (category is not None or platform is not None) else None
    if target_length is not None and (type(target_length) not in (float, int) or not .001 <= target_length <= 10000):
        raise Problem(422, tr("target_length 需为 0.001 到 10000 米"))
    turnaround_draw.require(store)
    job_id = f"r3d_{uuid.uuid4().hex[:12]}"
    jd = _job_dir(store, job_id)
    jd.mkdir(parents=True)
    src = jd / "concept_source.png"
    image.save(src)
    job = {
        "id": job_id, "name": name.strip()[:60] or tr("概念模型 {time}", time=time.strftime('%m-%d %H:%M')),
        "kind": "concept", "stage": "preparing", "method": "local", "createdAt": time.time(),
        "referenceFile": src.name, "referencePath": str(src), "sourcePath": str(src),
        "params": {"targetLength": target_length, "method": "local", "budget": budget, "materialPlan": material_plan},
    }
    from . import projects
    projects.record_item(store, "reference_job", job_id)
    return _launch(store, job, _claim(jd), run_async)


def rerun_concept(store: Store, job_id: str, *, charge_again: bool = False, run_async: bool = False) -> dict[str, Any]:
    """Go on with a failed concept job. Views it already has go back to review instead of being drawn again.

    `charge_again`: a person agreed to a second drawing although the first request may have been paid for."""
    from . import turnaround_draw

    get_job(store, job_id)  # settles a job that a restart interrupted
    lease = _claim(_job_dir(store, job_id))
    try:
        job = _read(_job_dir(store, job_id))
        if job.get("kind") != "concept" or job["stage"] != "failed":
            raise Problem(409, tr("仅失败的概念图任务可以重新运行"))
        job.update(error=None, errorCode=None, finishedAt=None)
        if job.get("viewPaths"):
            job.update(stage="review", approvedAt=None)
            _write(store, job)
            lease.close()
            return job
        turnaround_draw.require(store)
        if charge_again:
            job["asked"] = None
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
        if job.get("kind") != "concept" or job["stage"] != "review":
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
            job.update(viewPaths=views, referenceFile=sheet.name, referencePath=str(sheet))
        edits = list(dict.fromkeys([*job.get("editedViews", []), *replacements]))
        job.update(stage="queued", editedViews=edits, approvedAt=time.time())
    except BaseException:
        lease.close()
        raise
    return _launch(store, job, lease, run_async)


def approve_concept_upload(store: Store, job_id: str, replacements: dict[str, str]) -> dict[str, Any]:
    images = {key: _decode_image(value, min_size=16) for key, value in replacements.items()}
    return approve_concept(store, job_id, images, run_async=True)


def _run_local(store: Store, job: dict[str, Any], ref: str) -> None:
    from .local_reconstruction import reconstruct

    job.update(method="local", stage="generating")
    _write(store, job)
    if job.get("kind") == "concept":
        inputs = {"views": {k: str(store.resolve(v)) for k, v in job["viewPaths"].items()}, "concept": True}
        if job.get("editedViews"):
            inputs["edited_views"] = job["editedViews"]
    else:
        inputs = {"ref_4view_path": ref, "resolution": 96}
    result = reconstruct(
        store,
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
            ref = str(jd / job["referenceFile"])
            if job.get("kind") == "concept":
                if not job.get("approvedAt"):
                    raise RuntimeError(tr("请先确认建模视图"))
                job["startedAt"] = time.time()
                _run_local(store, job, ref)
                return
            job.update(stage="checking", startedAt=time.time())
            _write(store, job)
            chk = _call_model_3d(store, "reference_check", {"ref_image_path": ref})
            if not chk.get("ok"):
                raise RuntimeError((chk.get("error") or {}).get("message") or tr("参考图自检失败"))
            c = chk["data"]
            if c.get("available") is False:
                raise RuntimeError(c.get("reason") or tr("参考图自检失败"))
            job["referenceCheck"] = {
                "verdict": c.get("verdict"),
                "geometryCeiling": c.get("geometryCeiling"),
                "summary": c.get("summary"),
                "worstView": c.get("worstView"),
                "crossViewAspectErrorPct": c.get("crossViewAspectErrorPct"),
                "perView": {k: {"ceilingScore": v.get("ceilingScore"), "unsupportedPct": v.get("unsupportedPct")}
                            for k, v in (c.get("perView") or {}).items()},
                "sheet": _copy_media(c.get("sheetPath"), jd, "refcheck"),
            }
            if job["method"] in ("local", "auto"):
                _run_local(store, job, ref)
                return
            params: dict[str, Any] = {
                "ref_image_path": ref,
                "session_id": job_id,
                "construction_views": ["iso"],
            }
            if job["params"].get("targetLength"):
                params["target_length"] = job["params"]["targetLength"]
            job["stage"] = "generating"
            _write(store, job)
            try:
                if job["method"] == "tripo_web":
                    params.update(base_asset_id=_generate_tripo_web(store, job, ref, jd), base_source="tripo_web")
                elif job["method"] == "tripo":
                    params.update(base_glb_path=_generate_tripo(store, job, ref, jd), base_source="tripo")
                else:
                    raise RuntimeError(tr("未知的四视图建模方式"))
            except Exception as exc:
                if isinstance(job.get("tripo"), dict):
                    job["tripo"]["status"] = "failed"
                raise RuntimeError(str(getattr(exc, "user_message", "") or exc)[:400]) from exc
            job["stage"] = "building"
            _write(store, job)
            res = _call_model_3d(store, "reference_to_3d", {**params, "name": job.get("name") or job_id})
            if not res.get("ok"):
                raise RuntimeError((res.get("error") or {}).get("message") or tr("四视图建模失败"))
            d = res["data"]
            fid = d.get("fidelity") or {}
            caps = d.get("captures") or {}
            renders = {}
            for view in ("iso", "top", "front", "side"):
                src = next((v for k, v in caps.items() if k.endswith(view) or k == view), None)
                name = _copy_media(src, jd, f"render_{view}")
                if name:
                    renders[view] = name
            job.update(
                stage="completed",
                finishedAt=time.time(),
                stages=d.get("stages"),
                scores={
                    **{k: fid.get(k) for k in ("geometryScore", "appearanceScore", "structureScore", "overallScore", "geometryVsCeiling",
                                               "constructionScore", "heldOutViews", "orthoGeometryScore", "isoScored")},
                    "geometryCeiling": fid.get("geometryCeiling") or (fid.get("reference") or {}).get("geometryCeiling")
                    or job["referenceCheck"].get("geometryCeiling"),
                },
                perView=_view_scores(fid),
                hints=(fid.get("hints") or [])[:6],
                base={k: (d.get("baseImport") or {}).get(k) for k in ("triangles", "meshCount", "elapsedSec")} if d.get("baseImport") else None,
                timingsS=d.get("timingsS"),
                summary=d.get("summary"),
                renders=renders,
                fidelitySheet=_copy_media(fid.get("sheetPath"), jd, "fidelity"),
                # the camera fitted to the reference iso panel: render any other candidate with it to compare fairly
                isoCamera={k: (d.get("isoCameraFit") or {}).get(k) for k in ("isoAzimuthDeg", "isoElevationDeg", "isoLens", "distanceMult", "bestIoU")}
                if (d.get("isoCameraFit") or {}).get("ok") else None,
                assetId=(d.get("asset") or {}).get("id"),
                sessionId=d.get("sessionId"),
            )
            _write(store, job)
        except Exception as exc:  # the UI shows the message; the job stays inspectable
            job.update(stage="failed", finishedAt=time.time(), error=str(exc)[:600], errorCode=getattr(exc, "code", None))
            _write(store, job)


def _resolve_method(caps: dict[str, Any], method: str) -> str:
    """No provider, credentials, or desktop state can opt a local job into a paid route."""
    if method not in METHODS:
        raise Problem(422, tr("未知的生成方式：{method}", method=method))
    if method in ("local", "auto"):
        return "local"
    api_ready = bool((caps.get("tripo") or {}).get("configured"))
    web_ready = bool((caps.get("tripoWeb") or {}).get("desktopOnline"))
    if method == "tripo" and not api_ready:
        raise Problem(422, tr("还没有配置 Tripo API Key：请在「AI 渠道」里填写，或改用 Tripo 网页版"))
    if method == "tripo_web" and not web_ready:
        raise Problem(422, tr("没有连上 AssetStudio 桌面版：Tripo 网页版生成需要打开桌面版"))
    return method


def start_job(store: Store, *, image_base64: str, name: str = "", target_length: float | None = None,
              method: str = "local", texture_quality: str = "standard",
              material_plan: dict[str, Any] | None = None, run_async: bool = True) -> dict[str, Any]:
    if texture_quality not in ("standard", "detailed"):
        raise Problem(422, f"Unsupported textureQuality: {texture_quality!r} (allowed: standard, detailed)")
    resolved = _resolve_method(capabilities(store) if method in ("tripo", "tripo_web") else {}, method)
    if resolved == "local":
        from .local_reconstruction import checked_material_plan
        checked_material_plan(material_plan)
    im = _decode_image(image_base64)
    job_id = f"r3d_{uuid.uuid4().hex[:12]}"
    jd = _job_dir(store, job_id)
    jd.mkdir(parents=True, exist_ok=True)
    im.save(jd / "reference.png")
    job = {
        "id": job_id,
        "name": (name or "").strip()[:60] or tr("四视图模型 {time}", time=time.strftime('%m-%d %H:%M')),
        "stage": "queued",
        "createdAt": time.time(),
        "referenceFile": "reference.png",
        "referenceSize": list(im.size),
        "method": resolved,
        "params": {"targetLength": float(target_length) if target_length else None, "method": method,
                   "textureQuality": texture_quality, "materialPlan": material_plan},
    }
    from . import projects
    projects.record_item(store, "reference_job", job_id)
    return _launch(store, job, _claim(jd), run_async)


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    """Job as the UI sees it: media file names become URLs."""
    out = dict(job)
    jid = job["id"]
    out["referenceUrl"] = _media_url(jid, job.get("referenceFile") or "reference.png")
    if job.get("kind") == "concept":
        out["sourceUrl"] = _media_url(jid, Path(job["sourcePath"]).name)
        out["viewUrls"] = {k: _media_url(jid, Path(v).name) for k, v in (job.get("viewPaths") or {}).items()}
    rc = dict(out.get("referenceCheck") or {})
    if rc.get("sheet"):
        rc["sheetUrl"] = _media_url(jid, rc["sheet"])
    if rc:
        out["referenceCheck"] = rc
    out["renderUrls"] = {k: _media_url(jid, v) for k, v in (job.get("renders") or {}).items()}
    if job.get("fidelitySheet"):
        out["fidelitySheetUrl"] = _media_url(jid, job["fidelitySheet"])
    tr = job.get("tripo")
    if isinstance(tr, dict) and tr.get("input"):
        out["tripo"] = {**tr, "inputUrl": _media_url(jid, tr["input"])}
    out.setdefault("method", "hull")  # jobs from before Tripo: built with the (since removed) visual hull
    return out
