"""Reuse verified checks for byte-identical stages of the same run only."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from copy import deepcopy

from ... import blender, stage_quality
from ...memory_cache import MemoryCache
from ...store import Problem, file_digest

_reports = MemoryCache(16 * 1024 * 1024)


def refused(exc):
    """Whether a check says itself that it is not possible with this model or on this computer. Whatever else ends a check is a
    failure of a program and tells nothing about the model."""
    return isinstance(exc, (ValueError, blender.NotInstalled)) or (isinstance(exc, Problem) and exc.status == 422)


def once(job):
    """Share the exact surface inspection or its error with the lighting check.

    Either caller may finish first. Never block a worker on another queued
    job, including in single-worker or serial mode.
    """
    result = Future()
    guard = threading.Lock()

    def read():
        with guard:
            if not result.done():
                try:
                    result.set_result(job())
                except BaseException as exc:
                    result.set_exception(exc)
        return result.result()

    return read


@contextmanager
def inspection_jobs(ctx, model, *, analytic, physics=False):
    """Overlap CPU checks, export round trips and lighting when resources permit."""
    from ..runtime import available_memory_gb

    headroom = (available_memory_gb() or 0.0) if analytic or physics else 0.0
    # Leave room for decoded images, the CPU geometry checks and the UI.
    size = model.stat().st_size / 1024**3
    parallel = analytic and headroom >= 2.4 + 10 * size
    cores = getattr(os, "process_cpu_count", os.cpu_count)() or 2
    # FBX expands packed textures into floats during export and a second
    # Cycles scene has independent decoded images and acceleration data.
    workers = 2 if cores >= 8 and headroom >= 6.5 + 42 * size else 1
    # The physics worker holds CPU geometry, not another Blender scene. Keep
    # the existing memory checks on export/lighting and leave a slot for the
    # invoking thread. A resumed run can have a smaller resource allowance.
    if physics:
        slots = ctx.parallel_capacity() - 1
        physics = slots > 0 and headroom >= 2.4 + 10 * size
        workers = max(1, min(slots, workers + int(physics)))
        parallel = parallel and slots > 0
    digest = file_digest(model)
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="asset-qa")

    def submit(job, *, geometry=False):
        def run():
            ctx.check_cancelled()
            return job()

        if not (physics if geometry else parallel):
            return run
        # The run's locale and process tracking bindings use ContextVars.
        return pool.submit(copy_context().run, run).result

    try:
        yield digest, submit
    finally:
        pool.shutdown(cancel_futures=True)  # after a failure nobody waits for what has not begun
    ctx.check_cancelled()
    if digest != file_digest(model):
        raise ValueError("model changed during delivery checks")


def measured(ctx, kind, files, settings, compute):
    """No input checkpoint or mutable report is itself a cache authority."""
    ctx.check_cancelled()

    def fingerprint():
        return (
            str(ctx.store.root),
            ctx.root_run_id,
            kind,
            tuple(file_digest(p) for p in files),
            json.dumps(
                [stage_quality.load_stage_thresholds(kind), settings],
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )

    key = fingerprint()
    previous = _reports.get(key)
    if previous is not None:
        return deepcopy(previous)
    report = compute()
    ctx.check_cancelled()
    if key != fingerprint():
        raise RuntimeError("model or settings changed during inspection")
    if report.get("passed"):
        _reports.put(key, deepcopy(report))
    return report


def contract(state):
    """Portable geometric contract for all derivations, independent of the run folder."""
    from . import assemble

    source = assemble.interface_manifest(state)
    keep = ("id", "placements", "plannedPlacements", "interfaces", "embedIn")
    rows = [{k: row[k] for k in keep if k in row} for row in source["components"]]
    return {"physicalMounts": True, "targetLengthM": state.get("targetLength"), "components": rows}


def mounts(ctx, paths, manifest):
    from ... import assembly_interfaces, mesh_clearance

    owners = {p["id"]: c["id"] for c in manifest["components"] for p in c["placements"]}
    failures = []
    rows = []
    for level, path in enumerate(paths):
        ctx.check_cancelled()
        with mesh_clearance.inspection():
            result = assembly_interfaces.check_assembly_interfaces(path, manifest, owners)
        errors = [r["mismatch"] for r in result.get("sendBacks") or []]
        if not result["ok"] and not errors:
            errors = ["Incomplete interface or motion check"]
        checks = result.get("interfaceChecks") or []
        rows.append(
            {
                "level": level,
                "passed": result["ok"],
                "pairs": len(checks),
                "required": sum(bool(c.get("contactRequired")) for c in checks),
                "joints": len((result.get("joints") or {}).get("joints") or []),
                "failures": errors,
                "status": result.get("clearanceStatus"),
            }
        )
        failures.extend(f"LOD{level} {e}" for e in errors)
    return {"passed": bool(rows) and not failures, "rows": rows, "failures": failures}


def levels(ctx, paths, ratios, *, analytic, state=None):
    manifest = None
    if analytic and state:
        from . import game_mesh

        game = game_mesh.load_game(state)
        manifest = (game or {}).get("assemblyContract")
        if not manifest and state.get("modulePlan"):
            manifest = contract(state)

    def compute():
        result = stage_quality.check_lods(paths, ratios)
        if analytic:
            from ... import lod_visual

            cfg = stage_quality.load_stage_thresholds("lod")
            report = lod_visual.compare(paths, cfg, ctx.check_cancelled)
            result["metrics"]["visualContinuity"] = report
            result["checks"].append(
                {
                    "name": "visual_continuity",
                    "passed": report["passed"],
                    "value": len(report["failures"]),
                    "threshold": "0 transitions out of tolerance",
                    "detail": " / ".join(report["failures"]) or "All views passed",
                }
            )
            if not report["passed"]:
                result["passed"] = False
                result["defects"].extend("visual_continuity: " + x for x in report["failures"])
            if manifest:
                seats = mounts(ctx, paths, manifest)
                result["metrics"]["assemblyContinuity"] = seats
                result["checks"].append(
                    {
                        "name": "assembly_continuity",
                        "passed": seats["passed"],
                        "value": len(seats["failures"]),
                        "threshold": "All mounts and declared sweeps verified",
                        "detail": " / ".join(seats["failures"]) or "All assemblies passed",
                    }
                )
                if not seats["passed"]:
                    result["passed"] = False
                    result["defects"].extend("assembly_continuity: " + e for e in seats["failures"])
        return result

    return measured(ctx, "lod", paths, [ratios, analytic, manifest], compute) if analytic else compute()


def collision(ctx, model, colliders):
    return measured(ctx, "collision", [model], colliders, lambda: stage_quality.check_collision(model, colliders))


def joints(ctx, model, specs):
    return measured(ctx, "joints", [model], specs, lambda: stage_quality.check_joints(model, specs))
