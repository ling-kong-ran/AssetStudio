"""The least that a step around `website_steps.generate` does, as a whole workflow. The product has that step inside the graph that
builds a part (model3d/build.py `website`), after a plan and before Blender. The tests of what happens on a website start it alone."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from core_daemon.workflow import gates, website_steps
from core_daemon.workflow.types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition
from core_daemon.workflow.workshop_steps import picture_of


class One(TypedDict, total=False):
    site: str
    prompt: str
    picture: str | None
    assetId: str
    reason: str


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    given = dict(raw)
    picture = given.pop("imageBase64", None) or given.get("picture")
    return {**given, "picture": picture_of(store, picture, "picture") if picture else None}


def generate(state: dict[str, Any]) -> dict[str, Any]:
    ctx: Any = gates.context()
    wanted = website_steps.Task(
        id=website_steps.task_id(ctx.run_id, "model", gates.task_id(), 1), site=state["site"],
        picture=Path(state["picture"]) if state["picture"] else None, description=state["prompt"], good="",
        label=ctx.records.run(ctx.run_id)["title"])
    asset_id, outcome = website_steps.generate(wanted, lambda made: made)
    return {"assetId": asset_id, "reason": outcome.reason}


STEP = WorkflowDefinition(
    id="model_3d.standard", domain="model_3d", label="one model", main="main", stages=(StageSpec("make", "Make"),),
    graphs={"main": GraphSpec(name="main", state=One, entry="generate", nodes=(
        NodeSpec("generate", "generate", "make", "paid", generate, writes=("assetId",)),))},
    prepare=prepare, digest=lambda state: {"assetId": state["assetId"], "passed": True, "summary": state["reason"]})
