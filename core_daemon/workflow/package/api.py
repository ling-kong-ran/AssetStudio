"""What only a run of a paid workflow has over HTTP: the state of its use, and ending it so that the credits come back.

Everything else goes the way of every run: `/workflow/runs` starts it, with the fields of the form and `expectedCredits` in `input`,
and `/workflow/runs/{id}/again` starts a new one, with `expectedCredits` in `input` of the body."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ...i18n import tr
from ...store import Problem
from ..runtime import WorkflowRuntime
from . import paid


def _root(runtime: WorkflowRuntime, run_id: str) -> str:
    """The number of the whole run. That is what was paid for, also when a part is named."""
    run = runtime._need(runtime._root(run_id))
    if run["package"] is None:
        raise Problem(409, tr("这次制作没有花点数"), code="WORKFLOW_NOT_PAID")
    return run["run_id"]


def add_routes(router: APIRouter, runtime: WorkflowRuntime) -> None:
    @router.get("/packages/runs/{run_id}/use")
    def use(run_id: str) -> dict[str, Any]:
        """As `GET /cloud/workflows/runs/{run}`: `state`, `price`, `credits` (the balance), `closesAt`, `exportedAt`."""
        return paid.use_of(runtime.store, _root(runtime, run_id))

    @router.post("/packages/runs/{run_id}/end")
    def end(run_id: str) -> dict[str, Any]:
        """Stops the run for good, and the credits are back. 409 KEY_STEP_DONE when our server has worked out a step,
        RUN_EXPORTED when something was exported: then nothing has happened, and the run goes on."""
        root = _root(runtime, run_id)
        told = paid.end(runtime.store, root)
        runtime.cancel(root)
        return told
