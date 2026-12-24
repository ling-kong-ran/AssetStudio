"""Isolated per-component parallel runner with concurrency limit, retry, cancel, and resume.

Binding constraints observed throughout:
1. Job isolation: every component run gets its own scratch directory under `<data>/agent_scratch`
   and its own `workdir=` MCP URL via `agent_cli.build_mcp_command`. No two runs share a job
   directory and no file roots are widened. Hand-over goes through the daemon copying inputs into
   the run's own directory before launch and copying results into `<data>/exports/component_parallel`
   and the asset store before cleanup.
2. Cleanup order: a component's output is copied out to `<data>/exports/component_parallel` and
   imported into the asset store BEFORE its scratch directory is deleted, and its scratch directory
   is deleted BEFORE the component is marked `done`.
3. Unrestricted CLI gate: every component run goes through `agent_cli.require_cli_allowed`,
   `agent_cli.build_mcp_command`, `agent_cli.build_isolated_env`, and native-skills installation.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from . import agent_cli, agent_files, gltf_guard
from .component_contracts import isolated_contract_payload
from .i18n import current_locale, tr, use_locale
from .store import Problem, Store, file_digest, inspect_glb_meta

_LOG = logging.getLogger(__name__)

_STATE_LOCK = threading.Lock()
_ACTIVE_RUNS: dict[str, dict[str, Any]] = {}  # job_id -> {"cancel": Event, "procs": dict[str, Popen]}

DEFAULT_CONCURRENCY = 3
MAX_CONCURRENCY = 8
DEFAULT_MAX_ATTEMPTS = 3

COMPONENT_STATES = ("queued", "modeling", "checking", "done", "retrying", "failed", "cancelled")


# ---------------------------------------------------------------------------
# Paths and atomic state persistence
# ---------------------------------------------------------------------------

def parallel_export_root(store: Store, job_id: str) -> Path:
    root = store.exports / "component_parallel" / job_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def component_export_dir(store: Store, job_id: str, component_id: str) -> Path:
    d = parallel_export_root(store, job_id) / "components" / component_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def state_path(job_dir: Path) -> Path:
    return Path(job_dir) / "parallel_state.json"


def load_parallel_state(job_dir: Path) -> dict[str, Any] | None:
    p = state_path(job_dir)
    try:
        raw = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise Problem(500, tr("无法读取并行任务状态文件 {name}：{err}", name=p.name, err=exc)) from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise Problem(500, tr("并行任务状态文件 {name} 已损坏：{err}", name=p.name, err=exc)) from exc
    if not isinstance(data, dict):
        raise Problem(500, tr("并行任务状态文件 {name} 格式无效", name=p.name))
    return data


def save_parallel_state(job_dir: Path, state: dict[str, Any]) -> dict[str, Any]:
    """Save the progress of the parts in the job's folder, which is not made anew: the job may have been deleted."""
    state["updatedAt"] = round(time.time(), 3)
    comps = list((state.get("components") or {}).values())
    state["runningCount"] = sum(1 for c in comps if c.get("state") in ("modeling", "checking", "retrying"))
    p = state_path(job_dir)
    tmp = p.with_name(f"parallel_state.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        # On Windows a progress reader that has the file open makes the replace fail for a moment.
        for attempt in range(6):
            try:
                os.replace(tmp, p)
                return state
            except PermissionError:
                if attempt == 5:
                    tmp.unlink(missing_ok=True)
                    raise
                time.sleep(0.01 * (attempt + 1))
    except FileNotFoundError as exc:
        raise Problem(404, tr("未找到该建模任务")) from exc


def init_parallel_state(
    job_dir: Path,
    manifest: dict[str, Any],
    *,
    decision: dict[str, Any],
    concurrency: int = DEFAULT_CONCURRENCY,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, Any]:
    now = round(time.time(), 3)
    eff_conc = max(1, min(MAX_CONCURRENCY, int(concurrency or DEFAULT_CONCURRENCY)))
    components: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for comp in manifest.get("components") or []:
        cid = str(comp["id"])
        order.append(cid)
        placements = list(comp.get("placements") or [])
        components[cid] = {
            "id": cid,
            "label": str(comp.get("label") or cid),
            "instanceCount": max(1, len(placements)),
            "placements": placements,
            "state": "queued",
            "currentStep": None,
            "completedSteps": [],
            "attempts": 0,
            "maxAttempts": max(1, int(max_attempts)),
            "assetId": None,
            "masterPath": None,
            "masterSha256": None,
            "stepResults": {},
            "feedback": None,
            "error": None,
            "startedAt": None,
            "finishedAt": None,
            "elapsedSec": None,
            "timeline": [],
        }
    state: dict[str, Any] = {
        "schemaVersion": 1,
        "jobId": str(manifest.get("jobId") or Path(job_dir).name),
        "componentSetId": manifest.get("componentSetId"),
        "mode": str(decision.get("mode") or "parallel"),
        "decision": dict(decision),
        "concurrency": eff_conc,
        "stage": "building",
        "runningCount": 0,
        "order": order,
        "components": components,
        "assembly": {
            "state": "pending",
            "attempts": 0,
            "assetId": None,
            "reportPath": None,
            "interfaceChecks": [],
            "sendBacks": [],
            "error": None,
            "startedAt": None,
            "finishedAt": None,
            "elapsedSec": None,
        },
        "createdAt": now,
        "updatedAt": now,
        "finishedAt": None,
        "error": None,
    }
    return save_parallel_state(job_dir, state)


def _update_component(
    job_dir: Path,
    run_state: dict[str, Any],
    cid: str,
    **updates: Any,
) -> dict[str, Any]:
    with _STATE_LOCK:
        row = run_state["components"][cid]
        row.update(updates)
        save_parallel_state(job_dir, run_state)
        return dict(row)


def _append_timeline(
    job_dir: Path,
    run_state: dict[str, Any],
    cid: str,
    *,
    step: str,
    status: str,
    started_at: float,
    finished_at: float | None = None,
    ok: bool | None = None,
    note: str | None = None,
) -> None:
    with _STATE_LOCK:
        row = run_state["components"][cid]
        tl = list(row.get("timeline") or [])
        tl.append({
            "step": step,
            "state": status,
            "startedAt": round(started_at, 3),
            "finishedAt": round(finished_at, 3) if finished_at is not None else None,
            "durationSec": round(finished_at - started_at, 2) if finished_at is not None else None,
            "ok": ok,
            "note": str(note)[:240] if note else None,
        })
        row["timeline"] = tl[-40:]
        save_parallel_state(job_dir, run_state)


# ---------------------------------------------------------------------------
# Process lifecycle & cancellation
# ---------------------------------------------------------------------------

def _terminate_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        # An agent CLI is usually a .cmd launcher: ending only that leaves the agent running, with the job's files open.
        from .run_program import kill_process_tree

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


def _register_run(job_id: str) -> threading.Event:
    with _STATE_LOCK:
        entry = _ACTIVE_RUNS.get(job_id)
        if entry is None:
            entry = {"cancel": threading.Event(), "procs": {}}
            _ACTIVE_RUNS[job_id] = entry
        else:
            entry["cancel"].clear()
        return entry["cancel"]


def _register_proc(job_id: str, proc_key: str, proc: subprocess.Popen) -> None:
    with _STATE_LOCK:
        entry = _ACTIVE_RUNS.setdefault(job_id, {"cancel": threading.Event(), "procs": {}})
        entry["procs"][proc_key] = proc


def _unregister_proc(job_id: str, proc_key: str) -> None:
    with _STATE_LOCK:
        entry = _ACTIVE_RUNS.get(job_id)
        if entry is not None:
            entry["procs"].pop(proc_key, None)


def is_job_cancelled(job_id: str) -> bool:
    with _STATE_LOCK:
        entry = _ACTIVE_RUNS.get(job_id)
        return bool(entry and entry["cancel"].is_set())


def cancel_parallel_job(store: Store, job_id: str, job_dir: Path | None = None) -> dict[str, Any]:
    """Cancel a parallel component job: terminate ALL active component & assembly processes immediately."""
    procs_to_kill: list[subprocess.Popen] = []
    with _STATE_LOCK:
        entry = _ACTIVE_RUNS.setdefault(job_id, {"cancel": threading.Event(), "procs": {}})
        entry["cancel"].set()
        procs_to_kill = list(entry["procs"].values())
    for proc in procs_to_kill:
        _terminate_proc(proc)
    jdir = job_dir or (store.root / "agent_model_jobs" / job_id)
    state = load_parallel_state(jdir)
    if state is not None:
        with _STATE_LOCK:
            for row in (state.get("components") or {}).values():
                if row.get("state") in ("queued", "modeling", "checking", "retrying"):
                    row["state"] = "cancelled"
                    row["currentStep"] = None
            asm = state.get("assembly")
            if isinstance(asm, dict) and asm.get("state") in ("pending", "running", "checking", "retrying"):
                asm["state"] = "cancelled"
            state["stage"] = "cancelled"
            state["finishedAt"] = round(time.time(), 3)
            save_parallel_state(jdir, state)
    return {"ok": True, "jobId": job_id, "terminatedProcesses": len(procs_to_kill)}


# ---------------------------------------------------------------------------
# Isolated component workspace staging, prompt, and output collection
# ---------------------------------------------------------------------------

def _component_skill_excerpt() -> str:
    """Compact component modeling skill text handed to each isolated component run."""
    return (
        "Component Isolation Rules:\n"
        "- You own ONLY this single component defined in `contract.json` and shown in `sheet.png` inside your cwd.\n"
        "- Do NOT reference, inspect, or modify any other component or job directory.\n"
        "- Build geometry in exact glTF Y-up metres matching `contract.bounds.sizeYUp` and `contract.bounds.pivotYUp`.\n"
        "- Respect every neighbour interface in `contract.interfaces` (exact attach point, mating shape/size, clearance, joint axis/limits).\n"
        "- Keep triangles within `contract.budget.triangleBudget`, unwrap clean non-overlapping UVs, and author PBR materials matching `contract.material` / `contract.palette`.\n"
        "- Author Blender scripts inside your cwd and run them via AssetStudio MCP `model_3d(action='blender_build', params={'script_path': '...', 'category': '<weapon_prop for a weapon or handheld item, else scene_prop>', 'preserve_parts': true})`.\n"
        "- When finished, write `component_result.json` in your cwd containing `{\"asset_id\": \"<imported asset id>\", \"notes\": \"...\"}` or `{\"glb_path\": \"<relative path to .glb in cwd>\", \"notes\": \"...\"}`."
    )


def build_component_instruction(
    contract: dict[str, Any],
    *,
    feedback: str | None = None,
    attempt: int = 1,
    step_prompt: str | None = None,
) -> str:
    """Build the self-contained instruction for ONE component run (contains ONLY its contract)."""
    cid = contract["id"]
    label = contract.get("label") or cid
    bounds = contract.get("bounds") or {}
    budget = contract.get("budget") or {}
    lines = [
        f"Build isolated 3D component `{cid}` ({label}) in AssetStudio MCP (scope=model_3d).",
        f"Attempt: {attempt}.",
        "Read `contract.json` and inspect `sheet.png` in your working directory before writing any Blender script.",
        f"- Target size (Y-up metres): {bounds.get('sizeYUp')} | Center: {bounds.get('centerYUp')} | Pivot: {bounds.get('pivotYUp')}",
        f"- Placements count: {len(contract.get('placements') or [1])} (build this master component ONCE; assembly will instance all placements).",
        f"- Triangle budget: <= {budget.get('triangleBudget')} tris | Texture max: {budget.get('textureBudgetPx')}px.",
        f"- Interfaces count: {len(contract.get('interfaces') or [])} (read exact coordinates and joint constraints from `contract.json`).",
    ]
    if feedback:
        lines.append(f"- REQUIRED FIXES FROM PREVIOUS ATTEMPT / INTERFACE CHECK:\n{feedback}")
    if step_prompt:
        lines.append(step_prompt)
    lines.append(_component_skill_excerpt())
    return "\n".join(lines)


def _stage_component_workdir(
    store: Store,
    job_id: str,
    contract: dict[str, Any],
    *,
    extra_files: dict[str, Path] | None = None,
) -> Path:
    """Create a fresh isolated scratch directory under `<data>/agent_scratch` and copy ONLY this component's inputs."""
    cid = str(contract["id"])
    work_dir = agent_files.make_scratch_dir(store, f"comp_{job_id}_{cid}_")
    isolated = isolated_contract_payload(contract)
    (work_dir / "contract.json").write_text(json.dumps(isolated, ensure_ascii=False, indent=2), encoding="utf-8")
    src_sheet = contract.get("sourceSheetPath")
    if src_sheet and Path(str(src_sheet)).is_file():
        shutil.copy2(Path(str(src_sheet)), work_dir / "sheet.png")
    for rel_name, src_path in (extra_files or {}).items():
        if src_path.is_file():
            dst = work_dir / rel_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst)
    return work_dir


def _run_isolated_cli_process(
    store: Store,
    *,
    job_id: str,
    proc_key: str,
    work_dir: Path,
    instruction: str,
    cli_name: str,
    cli_exe: str,
    mcp_port: int | None,
    timeout_s: float,
    cancel_event: threading.Event,
    log_path: Path,
    build_cmd_fn: Callable[..., tuple[list[str], dict[str, str], Path | None]] | None = None,
) -> tuple[str | None, str, bool]:
    """Run one isolated CLI subprocess enforcing the unrestricted gate, `workdir=`, native skills, and cancel.

    Returns what the turn broke off with (None when it ran to its end), its output, and whether time ran out."""
    # Binding constraint #3: every parallel run passes through the unrestricted CLI gate.
    agent_cli.require_cli_allowed(store, cli_name)
    mcp_url, mcp_token = agent_cli.resolve_mcp_connection(store, mcp_port=mcp_port, scope="model_3d")
    custom_cli = agent_cli.get_cli_settings(store) if cli_name == "custom" else None
    builder = build_cmd_fn or agent_cli.build_mcp_command
    cmd, extra_env, temp_cfg = builder(
        store,
        cli_name,
        cli_exe,
        instruction,
        work_dir,
        mcp_url,
        mcp_token,
        custom_cli=custom_cli,
        scope="model_3d",
        read_dirs=agent_files.read_dirs(store),
    )
    env = agent_cli.build_isolated_env(extra=extra_env, cli_name=cli_name)
    timed_out = False
    rc = -1
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log_f:
            proc = subprocess.Popen(
                cmd,
                cwd=str(work_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            _register_proc(job_id, proc_key, proc)
            deadline = time.monotonic() + max(5.0, float(timeout_s))
            while proc.poll() is None:
                if cancel_event.is_set():
                    _terminate_proc(proc)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    _terminate_proc(proc)
                    break
                time.sleep(0.1)
            rc = int(proc.returncode) if proc.returncode is not None else -1
    finally:
        _unregister_proc(job_id, proc_key)
        if temp_cfg is not None:
            try:
                temp_cfg.unlink(missing_ok=True)
            except Exception:
                pass
    output_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    failure = agent_cli.turn_failure(rc, output_text)
    if failure:
        failure = tr("本地 {label} 命令行执行失败：{detail}", label=agent_cli.active_cli_label(store, cli_name), detail=failure)
    return failure, output_text, timed_out


def _collect_component_output(
    store: Store,
    *,
    job_id: str,
    component_id: str,
    work_dir: Path,
    output_text: str = "",
) -> tuple[str, Path, str]:
    """Read the component run's explicit `component_result.json` BEFORE scratch cleanup and persist it to exports + asset store."""
    del output_text
    res_file = work_dir / "component_result.json"
    if not res_file.is_file():
        raise Problem(422, tr("组件 {cid} 缺少结果文件 component_result.json", cid=component_id))
    try:
        payload = json.loads(res_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise Problem(422, tr("组件 {cid} 的结果文件无法解析：{exc}", cid=component_id, exc=exc)) from exc
    if not isinstance(payload, dict):
        raise Problem(422, tr("组件 {cid} 的结果文件格式无效，需要 JSON 对象", cid=component_id))

    asset_id: str | None = None
    glb_src: Path | None = None
    cand_aid = str(payload.get("asset_id") or "").strip()
    if cand_aid:
        asset_id = cand_aid
    cand_glb = str(payload.get("glb_path") or "").strip()
    if cand_glb:
        p = (work_dir / cand_glb).resolve() if not Path(cand_glb).is_absolute() else Path(cand_glb).resolve()
        if not p.is_relative_to(work_dir.resolve()) or not p.is_file():
            raise Problem(422, tr("组件 {cid} 的 glb_path 无效或文件不存在：{path}", cid=component_id, path=cand_glb))
        glb_src = p

    if asset_id is not None:
        store.asset(asset_id)
        src_path = store.asset_path(asset_id)
        if not src_path or not src_path.is_file():
            raise Problem(422, tr("组件 {cid} 引用的资产文件不存在：{aid}", cid=component_id, aid=asset_id))
        glb_src = src_path
    elif glb_src is not None:
        gltf_guard.check_model_uris(store, glb_src, f"component:{component_id}")
        inspect_glb_meta(glb_src)
        rec = store.import_path(
            glb_src,
            name=f"{job_id}_{component_id}",
            source=f"component_parallel:{job_id}:{component_id}",
        )
        asset_id = str(rec["id"])
    else:
        raise Problem(422, tr("组件 {cid} 的 component_result.json 缺少 asset_id 或 glb_path", cid=component_id))

    # Persist canonical copy in `<data>/exports/component_parallel/<job_id>/components/<cid>/master.glb`
    out_dir = component_export_dir(store, job_id, component_id)
    master_dst = out_dir / "master.glb"
    tmp_dst = out_dir / f"master.{uuid.uuid4().hex[:8]}.glb.tmp"
    shutil.copy2(glb_src, tmp_dst)
    inspect_glb_meta(tmp_dst)
    os.replace(tmp_dst, master_dst)
    sha = file_digest(master_dst)
    return asset_id, master_dst, sha


# ---------------------------------------------------------------------------
# Single-component execution (with isolated retry & cleanup-before-done)
# ---------------------------------------------------------------------------

def run_single_component(
    store: Store,
    *,
    job_id: str,
    job_dir: Path,
    state: dict[str, Any],
    contract: dict[str, Any],
    cli_name: str,
    cli_exe: str,
    mcp_port: int | None,
    timeout_s: float,
    cancel_event: threading.Event,
    post_steps_fn: Callable[..., dict[str, Any]] | None = None,
    run_post_steps: bool = True,
    build_cmd_fn: Callable[..., tuple[list[str], dict[str, str], Path | None]] | None = None,
    extra_feedback: str | None = None,
) -> dict[str, Any]:
    """Build and verify ONE component in isolation, retrying alone on failure up to `maxAttempts`."""
    cid = str(contract["id"])
    row = state["components"][cid]
    max_attempts = max(1, int(row.get("maxAttempts") or DEFAULT_MAX_ATTEMPTS))
    feedback = extra_feedback if extra_feedback is not None else row.get("feedback")
    comp_started = row.get("startedAt") or round(time.time(), 3)

    for attempt_idx in range(1, max_attempts + 1):
        if cancel_event.is_set():
            _update_component(job_dir, state, cid, state="cancelled", currentStep=None)
            return state["components"][cid]

        cur_attempt = int(state["components"][cid].get("attempts") or 0) + 1
        step_start = time.time()
        ui_state = "retrying" if (attempt_idx > 1 or extra_feedback) else "modeling"
        _update_component(
            job_dir,
            state,
            cid,
            state=ui_state,
            currentStep="model",
            attempts=cur_attempt,
            error=None,
            feedback=feedback,
            startedAt=comp_started,
        )

        work_dir = _stage_component_workdir(store, job_id, contract)
        log_path = component_export_dir(store, job_id, cid) / f"attempt_{cur_attempt}.log"
        instruction = build_component_instruction(contract, feedback=feedback, attempt=cur_attempt)

        try:
            failure, output_text, timed_out = _run_isolated_cli_process(
                store,
                job_id=job_id,
                proc_key=f"comp:{cid}:{cur_attempt}",
                work_dir=work_dir,
                instruction=instruction,
                cli_name=cli_name,
                cli_exe=cli_exe,
                mcp_port=mcp_port,
                timeout_s=timeout_s,
                cancel_event=cancel_event,
                log_path=log_path,
                build_cmd_fn=build_cmd_fn,
            )
            if cancel_event.is_set():
                agent_files.remove_work_dir(work_dir)
                _update_component(job_dir, state, cid, state="cancelled", currentStep=None)
                return state["components"][cid]
            if timed_out:
                raise Problem(504, tr("组件 {cid} 建模超时（超过 {sec} 秒）", cid=cid, sec=int(round(timeout_s))))
            if failure:
                raise Problem(502, failure)

            # Binding constraint #2: collect output to exports/store BEFORE removing scratch work_dir!
            asset_id, master_path, master_sha = _collect_component_output(
                store,
                job_id=job_id,
                component_id=cid,
                work_dir=work_dir,
                output_text=output_text,
            )
            _append_timeline(job_dir, state, cid, step="model", status="modeling", started_at=step_start, finished_at=time.time(), ok=True)
            # Remove scratch dir BEFORE moving to checking / marking done.
            agent_files.remove_work_dir(work_dir)

            # Execute post-modeling steps (data-driven list from core_daemon/data/component_steps.json)
            step_results: dict[str, Any] = {"model": {"ok": True, "assetId": asset_id, "masterSha256": master_sha}}
            completed_steps = ["model"]
            eff_post_fn = post_steps_fn
            if eff_post_fn is None and run_post_steps:
                from .component_steps import run_post_modeling_steps

                eff_post_fn = run_post_modeling_steps
            if eff_post_fn is not None:
                _update_component(
                    job_dir,
                    state,
                    cid,
                    state="checking",
                    currentStep="checking",
                    assetId=asset_id,
                    masterPath=str(master_path),
                    masterSha256=master_sha,
                )
                post = eff_post_fn(
                    store=store,
                    job_id=job_id,
                    job_dir=job_dir,
                    state=state,
                    contract=contract,
                    asset_id=asset_id,
                    master_path=master_path,
                    cli_name=cli_name,
                    cli_exe=cli_exe,
                    mcp_port=mcp_port,
                    timeout_s=timeout_s,
                    cancel_event=cancel_event,
                    build_cmd_fn=build_cmd_fn,
                )
                step_results.update(post.get("stepResults") or {})
                completed_steps.extend(post.get("completedSteps") or [])
                if cancel_event.is_set():
                    _update_component(job_dir, state, cid, state="cancelled", currentStep=None)
                    return state["components"][cid]
                if not post.get("ok", True):
                    raise Problem(422, str(post.get("feedback") or post.get("error") or tr("组件后处理检查未通过")))
                if post.get("assetId"):
                    asset_id = str(post["assetId"])
                if post.get("masterPath"):
                    master_path = Path(str(post["masterPath"]))
                    master_sha = file_digest(master_path)

            finished_at = round(time.time(), 3)
            # Scratch directory is already gone before marking state="done".
            _update_component(
                job_dir,
                state,
                cid,
                state="done",
                currentStep=None,
                completedSteps=completed_steps,
                assetId=asset_id,
                masterPath=str(master_path),
                masterSha256=master_sha,
                stepResults=step_results,
                feedback=None,
                error=None,
                finishedAt=finished_at,
                elapsedSec=round(finished_at - comp_started, 2),
            )
            return state["components"][cid]
        except Exception as exc:
            err_msg = str(exc) or tr("组件建模失败")
            _append_timeline(
                job_dir,
                state,
                cid,
                step=str(state["components"][cid].get("currentStep") or "model"),
                status="failed",
                started_at=step_start,
                finished_at=time.time(),
                ok=False,
                note=err_msg,
            )
            # Keep failed scratch dir cleaned up before next fresh retry so no stale files leak
            if work_dir.exists():
                agent_files.remove_work_dir(work_dir)
            feedback = err_msg
            if attempt_idx < max_attempts and not cancel_event.is_set():
                _update_component(
                    job_dir,
                    state,
                    cid,
                    state="retrying",
                    currentStep=None,
                    feedback=feedback,
                    error=err_msg,
                )
                continue
            finished_at = round(time.time(), 3)
            _update_component(
                job_dir,
                state,
                cid,
                state="cancelled" if cancel_event.is_set() else "failed",
                currentStep=None,
                feedback=feedback,
                error=err_msg,
                finishedAt=finished_at,
                elapsedSec=round(finished_at - comp_started, 2),
            )
            return state["components"][cid]

    return state["components"][cid]


# ---------------------------------------------------------------------------
# Resume verification & parallel batch orchestration
# ---------------------------------------------------------------------------

def _is_verified_done(store: Store, row: dict[str, Any]) -> bool:
    if row.get("state") != "done":
        return False
    mpath = row.get("masterPath")
    msha = row.get("masterSha256")
    aid = row.get("assetId")
    if not mpath or not msha or not aid:
        return False
    p = Path(str(mpath))
    if not p.is_file() or file_digest(p) != msha:
        return False
    try:
        store.asset(str(aid))
    except Problem as exc:
        if exc.status == 404:
            return False
        raise
    return True


def prepare_state_for_resume(store: Store, job_dir: Path, state: dict[str, Any]) -> list[str]:
    """Keep verified `done` components intact; reset interrupted/failed ones to `queued` and return pending IDs."""
    pending: list[str] = []
    with _STATE_LOCK:
        for cid in state.get("order") or list((state.get("components") or {}).keys()):
            row = state["components"][cid]
            if _is_verified_done(store, row):
                continue
            row["state"] = "queued"
            row["currentStep"] = None
            row["error"] = None
            pending.append(cid)
        state["stage"] = "building" if pending else "assembling"
        state["error"] = None
        state["finishedAt"] = None
        save_parallel_state(job_dir, state)
    return pending


def run_components_parallel(
    store: Store,
    *,
    job_id: str,
    job_dir: Path,
    manifest: dict[str, Any],
    state: dict[str, Any],
    cli_name: str,
    cli_exe: str,
    mcp_port: int | None = None,
    concurrency: int | None = None,
    component_timeout_s: float = 900.0,
    resume: bool = False,
    only_components: list[str] | None = None,
    feedback_by_component: dict[str, str] | None = None,
    post_steps_fn: Callable[..., dict[str, Any]] | None = None,
    run_post_steps: bool = True,
    build_cmd_fn: Callable[..., tuple[list[str], dict[str, str], Path | None]] | None = None,
) -> dict[str, Any]:
    """Run up to `concurrency` isolated component runs in parallel; queue the rest."""
    # Gate once upfront too so unrestricted CLIs fail fast before spawning threads.
    agent_cli.require_cli_allowed(store, cli_name)
    cancel_event = _register_run(job_id)
    eff_conc = max(1, min(MAX_CONCURRENCY, int(concurrency or state.get("concurrency") or DEFAULT_CONCURRENCY)))
    with _STATE_LOCK:
        state["concurrency"] = eff_conc
        save_parallel_state(job_dir, state)

    contracts_by_id = {str(c["id"]): c for c in (manifest.get("components") or [])}
    if only_components is not None:
        target_ids = [cid for cid in only_components if cid in contracts_by_id]
    elif resume:
        target_ids = prepare_state_for_resume(store, job_dir, state)
    else:
        target_ids = [
            cid
            for cid in (state.get("order") or list(contracts_by_id))
            if not _is_verified_done(store, state["components"][cid])
        ]

    if not target_ids:
        return state

    locale = current_locale()
    feedback_map = dict(feedback_by_component or {})

    def _worker(cid: str) -> dict[str, Any]:
        with use_locale(locale):
            return run_single_component(
                store,
                job_id=job_id,
                job_dir=job_dir,
                state=state,
                contract=contracts_by_id[cid],
                cli_name=cli_name,
                cli_exe=cli_exe,
                mcp_port=mcp_port,
                timeout_s=component_timeout_s,
                cancel_event=cancel_event,
                post_steps_fn=post_steps_fn,
                run_post_steps=run_post_steps,
                build_cmd_fn=build_cmd_fn,
                extra_feedback=feedback_map.get(cid),
            )

    with ThreadPoolExecutor(max_workers=eff_conc, thread_name_prefix=f"comp-par-{job_id[:8]}") as pool:
        futures = {pool.submit(_worker, cid): cid for cid in target_ids}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                cid = futures[fut]
                _LOG.exception("Component %s worker raised unexpectedly", cid)
                _update_component(job_dir, state, cid, state="failed", currentStep=None, error=str(exc))

    with _STATE_LOCK:
        if cancel_event.is_set():
            state["stage"] = "cancelled"
            state["finishedAt"] = round(time.time(), 3)
        else:
            failed = [cid for cid, row in state["components"].items() if row.get("state") == "failed"]
            if failed:
                state["stage"] = "failed"
                state["error"] = tr("以下组件建模失败：{ids}", ids=", ".join(failed))
                state["finishedAt"] = round(time.time(), 3)
        save_parallel_state(job_dir, state)
    return state
