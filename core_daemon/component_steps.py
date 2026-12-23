"""Data-driven per-component post-modeling step pipeline.

The ordered list of per-component steps lives in `core_daemon/data/component_steps.json`
(not hardcoded in orchestration) so future steps (such as texture/material generation from
branch `material-first`) slot in purely by adding data entries (and optional daemon handlers).

Execution decision per step:
- `in_component_run`: `model` runs in the component's own isolated CLI process with full
  Blender authoring context for that part.
- `daemon`: `shape_check`, `topology_scale_check`, `uv_material_check` run deterministically
  in-process against the exported component GLB + contract + sheet (fast, repeatable, zero
  token cost, no self-reporting bias).
- `fresh_run`: `component_review` (and any future agentic step such as `material_bake`)
  runs in a fresh isolated scratch directory under `<data>/agent_scratch` with its own
  `workdir=` MCP URL so visual review has zero confirmation bias from the modeling transcript.
"""
from __future__ import annotations

import io
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from . import agent_cli
from .component_contracts import isolated_contract_payload
from .component_inspection import inspect_component
from .component_parallel import (
    _append_timeline,
    _collect_component_output,
    _run_isolated_cli_process,
    _update_component,
    component_export_dir,
)
from .delivery_audit import audit_delivery
from .i18n import tr
from .local_reconstruction import reference_inputs
from .motion_edit import _get_buffer_bytes, _load_glb
from .store import Problem, Store

StepHandler = Callable[[dict[str, Any]], dict[str, Any]]
_STEP_HANDLERS: dict[str, StepHandler] = {}


def default_steps_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "component_steps.json"


def load_component_steps(steps_path: Path | None = None) -> list[dict[str, Any]]:
    """Load the ordered per-component step list from JSON data."""
    p = Path(steps_path) if steps_path is not None else default_steps_path()
    raw = json.loads(p.read_text(encoding="utf-8"))
    steps = raw.get("steps") if isinstance(raw, dict) else raw
    if not isinstance(steps, list):
        return []
    return [dict(s) for s in steps if isinstance(s, dict) and s.get("enabled", True)]


def register_step_handler(name: str, fn: StepHandler) -> None:
    """Register a daemon step handler so new steps in `component_steps.json` need no orchestration changes."""
    _STEP_HANDLERS[str(name)] = fn


def get_step_handler(name: str) -> StepHandler | None:
    return _STEP_HANDLERS.get(str(name))


# ---------------------------------------------------------------------------
# Built-in deterministic daemon step handlers
# ---------------------------------------------------------------------------

def _handle_shape_check(ctx: dict[str, Any]) -> dict[str, Any]:
    contract = ctx["contract"]
    master_path = Path(ctx["master_path"])
    out_dir = Path(ctx["out_dir"])
    cfg = ctx.get("config") or {}
    min_iou = float(cfg.get("minSilhouetteIoU", 55.0))
    warn_iou = float(cfg.get("warnSilhouetteIoU", 75.0))

    sheet_src = contract.get("sourceSheetPath")
    sheet_dst = out_dir / "sheet.png"
    masks: dict[str, Any] = {}
    sheet_warning: str | None = None
    if sheet_src and Path(str(sheet_src)).is_file():
        if Path(str(sheet_src)).resolve() != sheet_dst.resolve():
            shutil.copy2(Path(str(sheet_src)), sheet_dst)
        try:
            masks, _ = reference_inputs(sheet_dst, None)
        except Exception as exc:
            masks = {}
            sheet_warning = f"reference_inputs failed for {sheet_dst.name}: {exc}"

    audit = audit_delivery(master_path, masks=masks or None, top_orientation="y_horiz", any_heading=True)
    ctx["audit"] = audit

    # Render 6-view color + clay inspection next to master.glb
    inspect_item = {
        "id": contract["id"],
        "label": contract.get("label") or contract["id"],
        "details": contract.get("details") or [],
        "check": {
            "radialCounts": {
                k: {"expected": int(v)}
                for k, v in (contract.get("radialCounts") or {}).items()
            }
        } if contract.get("radialCounts") else {},
    }
    inspection = inspect_component(out_dir, master_path, inspect_item)
    ctx["inspection"] = inspection

    issues: list[str] = []
    warnings: list[str] = list(inspection.get("inspectionWarnings") or [])
    if sheet_warning:
        warnings.append(sheet_warning)
    if not audit.get("triangles"):
        issues.append(tr("组件网格为空（0 三角面）"))

    mean_iou = audit.get("meanSilhouetteIoU")
    if masks and mean_iou is not None:
        if float(mean_iou) < min_iou:
            issues.append(
                tr("组件轮廓与四视图平均重合率仅 {iou}%（低于 {min_iou}%），请对照 sheet.png 修正外形", iou=round(float(mean_iou), 1), min_iou=min_iou)
            )
        elif float(mean_iou) < warn_iou:
            warnings.append(tr("组件轮廓平均重合率 {iou}%，建议检查四视图贴合度", iou=round(float(mean_iou), 1)))

    for view, row in (inspection.get("clayRadialCounts") or {}).items():
        if row.get("status") == "mismatch":
            issues.append(
                tr("{view} 视角白模环形阵列预期 {expected} 个，检测到 {count} 个", view=view, expected=row.get("expected"), count=row.get("count"))
            )

    return {
        "ok": not issues,
        "issues": issues,
        "warnings": warnings,
        "triangles": audit.get("triangles"),
        "meanSilhouetteIoU": mean_iou,
        "perViewIoU": audit.get("perViewIoU"),
        "inspectionPath": inspection.get("inspectionPath"),
        "inspectionRenders": inspection.get("inspectionRenders"),
        "clayRadialCounts": inspection.get("clayRadialCounts"),
    }


def _handle_topology_scale_check(ctx: dict[str, Any]) -> dict[str, Any]:
    contract = ctx["contract"]
    master_path = Path(ctx["master_path"])
    cfg = ctx.get("config") or {}
    max_overrun = float(cfg.get("maxBudgetOverrunFactor", 1.6))
    max_aspect_err = float(cfg.get("maxAspectRatioError", 0.45))

    audit = ctx.get("audit") or audit_delivery(master_path, top_orientation="y_horiz")
    ctx["audit"] = audit

    issues: list[str] = []
    warnings: list[str] = []

    tris = int(audit.get("triangles") or 0)
    degen = int(audit.get("degenerateTriangles") or 0)
    if tris <= 0:
        issues.append(tr("组件网格没有有效三角面"))
    if degen > 0:
        issues.append(tr("组件存在 {n} 个退化三角面，请清理零面积面", n=degen))

    tri_budget = int((contract.get("budget") or {}).get("triangleBudget") or 0)
    if tri_budget > 0 and tris > int(round(tri_budget * max_overrun)):
        issues.append(
            tr("组件三角面数 {tris} 远超契约预算 {budget}（上限容差 {cap}）", tris=tris, budget=tri_budget, cap=int(round(tri_budget * max_overrun)))
        )
    elif tri_budget > 0 and tris > tri_budget:
        warnings.append(tr("组件三角面数 {tris} 高于预算 {budget}，装配减面阶段将压缩", tris=tris, budget=tri_budget))

    # Compare mesh proportions against contract bounds.sizeYUp
    target_size = (contract.get("bounds") or {}).get("sizeYUp")
    bbox = audit.get("bounds") or {}
    actual_size = bbox.get("size")
    aspect_err = None
    if isinstance(target_size, list) and len(target_size) == 3 and isinstance(actual_size, list) and len(actual_size) == 3:
        t_arr = np.asarray(target_size, dtype=float)
        a_arr = np.asarray(actual_size, dtype=float)
        if np.all(t_arr > 1e-6) and np.all(a_arr > 1e-6):
            t_norm = t_arr / float(t_arr.max())
            a_norm = a_arr / float(a_arr.max())
            aspect_err = round(float(np.max(np.abs(a_norm - t_norm))), 3)
            if aspect_err > max_aspect_err:
                warnings.append(
                    tr("组件长宽高比例与契约 sizeYUp 偏差 {err}（实际 {actual}，目标 {target}）", err=aspect_err, actual=[round(float(x), 3) for x in actual_size], target=[round(float(x), 3) for x in target_size])
                )

    return {
        "ok": not issues,
        "issues": issues,
        "warnings": warnings,
        "triangles": tris,
        "triangleBudget": tri_budget,
        "degenerateTriangles": degen,
        "actualSize": actual_size,
        "targetSize": target_size,
        "aspectError": aspect_err,
    }


def _inspect_glb_texture_sizes(glb_path: Path) -> list[dict[str, Any]]:
    sizes: list[dict[str, Any]] = []
    doc = _load_glb(glb_path)
    for idx, img in enumerate(doc.gltf.get("images") or []):
        if "bufferView" not in img:
            continue
        bv = doc.gltf["bufferViews"][img["bufferView"]]
        raw = _get_buffer_bytes(doc, bv["buffer"])
        start = bv.get("byteOffset", 0)
        payload = bytes(memoryview(raw)[start : start + bv["byteLength"]])
        with Image.open(io.BytesIO(payload)) as im:
            sizes.append({"index": idx, "name": img.get("name") or f"img_{idx}", "width": im.width, "height": im.height})
    return sizes


def _handle_uv_material_check(ctx: dict[str, Any]) -> dict[str, Any]:
    contract = ctx["contract"]
    master_path = Path(ctx["master_path"])
    cfg = ctx.get("config") or {}
    require_materials = bool(cfg.get("requireMaterials", False))
    check_tex_budget = bool(cfg.get("checkTextureBudget", True))

    audit = ctx.get("audit") or audit_delivery(master_path, top_orientation="y_horiz")
    ctx["audit"] = audit

    issues: list[str] = []
    warnings: list[str] = []

    uv_issues: list[str] = []  # the ones another unwrap solves
    zero_uv = int(audit.get("zeroAreaTexturedUVs") or 0)
    if zero_uv > 0:
        uv_issues.append(tr("组件存在 {n} 个零面积贴图 UV 三角面，请重新展开 UV", n=zero_uv))

    surf_mats = audit.get("surfaceMaterials") or {}
    invalid_maps = int(surf_mats.get("invalidMapCount") or 0)
    uv_only = min(invalid_maps, int(surf_mats.get("invalidUvMapCount") or 0))
    if uv_only and not zero_uv:
        uv_issues.append(tr("有 {n} 个材质贴图通道的 UV 无效，请重新展开 UV", n=uv_only))
    issues += uv_issues
    if invalid_maps > uv_only:
        issues.append(tr("组件包含 {n} 张损坏或无法读取的材质贴图", n=invalid_maps - uv_only))

    mat_count = int(surf_mats.get("materialCount") or audit.get("materialCount") or 0)
    if require_materials and mat_count <= 0:
        issues.append(tr("组件缺少 PBR 材质定义"))
    elif mat_count <= 0 and (contract.get("material") or contract.get("palette")):
        warnings.append(tr("组件尚未赋予材质，建议按契约材质与色板配置 PBR 材质"))

    tex_sizes = _inspect_glb_texture_sizes(master_path)
    tex_cap = int((contract.get("budget") or {}).get("textureBudgetPx") or 0)
    if check_tex_budget and tex_cap > 0:
        oversized = [t for t in tex_sizes if max(t["width"], t["height"]) > tex_cap]
        if oversized:
            warnings.append(
                tr("组件有 {n} 张贴图分辨率超过契约上限 {cap}px", n=len(oversized), cap=tex_cap)
            )

    return {
        "ok": not issues,
        "issues": issues,
        "uvIssues": uv_issues,
        "warnings": warnings,
        "zeroAreaTexturedUVs": zero_uv,
        "invalidMapCount": invalid_maps,
        "materialCount": mat_count,
        "textures": tex_sizes,
        "textureBudgetPx": tex_cap,
    }


register_step_handler("shape_check", _handle_shape_check)
register_step_handler("topology_scale_check", _handle_topology_scale_check)
register_step_handler("uv_material_check", _handle_uv_material_check)


# ---------------------------------------------------------------------------
# Fresh-run agent step execution (e.g. component_review or future material step)
# ---------------------------------------------------------------------------

def _parse_review_json(work_dir: Path, output_text: str) -> dict[str, Any]:
    review_file = work_dir / "review.json"
    if review_file.is_file():
        try:
            data = json.loads(review_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Problem(422, tr("独立复核结果文件 review.json 无效：{err}", err=exc)) from exc
        if not isinstance(data, dict):
            raise Problem(422, tr("独立复核结果文件 review.json 格式无效"))
        return data
    reply_text, _logs, _err = agent_cli.extract_output_text(output_text)
    for blob in (reply_text, output_text):
        text = str(blob or "").strip()
        if not text:
            continue
        start = text.find("{")
        end = text.rfind("}")
        if 0 <= start < end:
            try:
                data = json.loads(text[start : end + 1])
                if isinstance(data, dict) and "accept" in data:
                    return data
            except ValueError:
                continue
    raise Problem(422, tr("独立复核未返回有效的 review.json 决策结果"))


def _run_fresh_step(
    store: Store,
    *,
    step: dict[str, Any],
    job_id: str,
    contract: dict[str, Any],
    out_dir: Path,
    master_path: Path,
    prior_results: dict[str, Any],
    cli_name: str,
    cli_exe: str,
    mcp_port: int | None,
    timeout_s: float,
    cancel_event: threading.Event,
    build_cmd_fn: Callable[..., tuple[list[str], dict[str, str], Path | None]] | None = None,
) -> dict[str, Any]:
    """Run one post-modeling step in a fresh isolated scratch dir (obeying Binding Constraints #1-#3)."""
    cid = str(contract["id"])
    sid = str(step["id"])
    work_dir = agent_cli.make_scratch_dir(store, f"step_{job_id}_{cid}_{sid}_")
    try:
        (work_dir / "contract.json").write_text(
            json.dumps(isolated_contract_payload(contract), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (work_dir / "checks.json").write_text(
            json.dumps(prior_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        sheet = out_dir / "sheet.png"
        if sheet.is_file():
            shutil.copy2(sheet, work_dir / "sheet.png")
        if step.get("stageMasterGlb") and master_path.is_file():
            shutil.copy2(master_path, work_dir / "master.glb")
        # Copy rendered color+clay inspection images into this fresh run's own dir
        insp_dir = work_dir / "inspection"
        for png in sorted(out_dir.glob("*-*.png")):
            insp_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(png, insp_dir / png.name)

        template = str(step.get("promptTemplate") or "").strip()
        if template:
            instruction = template.format(
                component_id=cid,
                label=contract.get("label") or cid,
                step_id=sid,
            )
        else:
            instruction = f"Run step `{sid}` for isolated component `{cid}` using `contract.json` and `checks.json` in cwd."

        log_path = out_dir / f"step_{sid}.log"
        rc, output_text, timed_out = _run_isolated_cli_process(
            store,
            job_id=job_id,
            proc_key=f"step:{cid}:{sid}",
            work_dir=work_dir,
            instruction=instruction,
            cli_name=cli_name,
            cli_exe=cli_exe,
            mcp_port=mcp_port,
            timeout_s=min(float(timeout_s), 300.0),
            cancel_event=cancel_event,
            log_path=log_path,
            build_cmd_fn=build_cmd_fn,
        )
        if cancel_event.is_set():
            return {"ok": False, "cancelled": True, "issues": [tr("已取消")]}
        if timed_out:
            return {"ok": False, "issues": [tr("步骤 {sid} 执行超时", sid=sid)]}
        if rc != 0:
            return {"ok": False, "issues": [tr("步骤 {sid} 进程异常退出（退出码 {rc}）", sid=sid, rc=rc)]}

        # Read output BEFORE deleting scratch dir (Binding Constraint #2)
        parsed = _parse_review_json(work_dir, output_text)
        # Optional updated GLB/asset hand-over for generative post-steps (e.g. material-first texture baking)
        updated_asset: dict[str, Any] = {}
        if step.get("collectOutput"):
            if (work_dir / "component_result.json").is_file():
                new_aid, new_master, new_sha = _collect_component_output(
                    store,
                    job_id=job_id,
                    component_id=cid,
                    work_dir=work_dir,
                    output_text=output_text,
                )
                updated_asset = {
                    "assetId": new_aid,
                    "masterPath": str(new_master),
                    "masterSha256": new_sha,
                }
        # Persist review copy to exports before cleanup
        (out_dir / f"step_{sid}_result.json").write_text(
            json.dumps(parsed, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        accepted = parsed.get("accept", True) is not False
        issues = [str(x).strip() for x in (parsed.get("issues") or []) if str(x).strip()]
        if not accepted and not issues:
            issues = [tr("组件 {cid} 独立复核未通过", cid=cid)]
        return {
            "ok": accepted,
            "accept": accepted,
            "issues": issues,
            "details": list(parsed.get("details") or []),
            **updated_asset,
        }
    finally:
        # Delete scratch dir BEFORE returning step completion (Binding Constraint #2)
        agent_cli._remove_work_dir(work_dir)


# ---------------------------------------------------------------------------
# Main post-modeling step runner (plugs directly into component_parallel)
# ---------------------------------------------------------------------------

def run_post_modeling_steps(
    *,
    store: Store,
    job_id: str,
    job_dir: Path,
    state: dict[str, Any],
    contract: dict[str, Any],
    asset_id: str,
    master_path: Path,
    cli_name: str,
    cli_exe: str,
    mcp_port: int | None,
    timeout_s: float,
    cancel_event: threading.Event,
    build_cmd_fn: Callable[..., tuple[list[str], dict[str, str], Path | None]] | None = None,
    steps: list[dict[str, Any]] | None = None,
    steps_path: Path | None = None,
) -> dict[str, Any]:
    """Execute all configured post-modeling steps from `component_steps.json` in order."""
    cid = str(contract["id"])
    out_dir = component_export_dir(store, job_id, cid)
    all_steps = list(steps) if steps is not None else load_component_steps(steps_path)
    post_steps = [s for s in all_steps if s.get("execution") != "in_component_run" and s.get("enabled", True)]

    step_results: dict[str, Any] = {}
    completed_steps: list[str] = []
    shared_ctx: dict[str, Any] = {
        "store": store,
        "job_id": job_id,
        "job_dir": job_dir,
        "contract": contract,
        "asset_id": asset_id,
        "master_path": master_path,
        "out_dir": out_dir,
    }

    for step in post_steps:
        if cancel_event.is_set():
            return {"ok": False, "cancelled": True, "stepResults": step_results, "completedSteps": completed_steps}
        sid = str(step["id"])
        ui_state = str(step.get("uiState") or "checking")
        execution = str(step.get("execution") or "daemon")
        required = bool(step.get("required", True))
        t0 = time.time()

        _update_component(job_dir, state, cid, state=ui_state, currentStep=sid)

        try:
            if execution == "daemon":
                handler_name = str(step.get("handler") or sid)
                handler = get_step_handler(handler_name)
                if handler is None:
                    raise ValueError(f"Unknown daemon step handler: {handler_name}")
                shared_ctx["config"] = dict(step.get("config") or {})
                shared_ctx["prior_results"] = dict(step_results)
                res = handler(shared_ctx)
            elif execution == "fresh_run":
                res = _run_fresh_step(
                    store,
                    step=step,
                    job_id=job_id,
                    contract=contract,
                    out_dir=out_dir,
                    master_path=Path(shared_ctx["master_path"]),
                    prior_results=step_results,
                    cli_name=cli_name,
                    cli_exe=cli_exe,
                    mcp_port=mcp_port,
                    timeout_s=timeout_s,
                    cancel_event=cancel_event,
                    build_cmd_fn=build_cmd_fn,
                )
                if res.get("assetId") and res.get("masterPath"):
                    shared_ctx["asset_id"] = res["assetId"]
                    shared_ctx["master_path"] = Path(res["masterPath"])
                    shared_ctx.pop("audit", None)
                    _update_component(
                        job_dir,
                        state,
                        cid,
                        assetId=res["assetId"],
                        masterPath=res["masterPath"],
                        masterSha256=res.get("masterSha256"),
                    )
            else:
                res = {"ok": True, "skipped": True}
        except Exception as exc:
            res = {"ok": False, "issues": [str(exc)]}

        step_results[sid] = res
        ok = bool(res.get("ok", True))
        note = "; ".join(str(x) for x in (res.get("issues") or [])[:3]) or None
        _append_timeline(job_dir, state, cid, step=sid, status=ui_state, started_at=t0, finished_at=time.time(), ok=ok, note=note)

        if ok:
            completed_steps.append(sid)
        elif required:
            issues = res.get("issues") or [tr("步骤 {sid} 未通过", sid=sid)]
            feedback = f"[{sid}] " + "; ".join(str(x) for x in issues)
            return {
                "ok": False,
                "failedStep": sid,
                "feedback": feedback,
                "error": feedback,
                "stepResults": step_results,
                "completedSteps": completed_steps,
            }
        else:
            completed_steps.append(sid)

    return {
        "ok": True,
        "assetId": shared_ctx["asset_id"],
        "masterPath": str(shared_ctx["master_path"]),
        "stepResults": step_results,
        "completedSteps": completed_steps,
    }
