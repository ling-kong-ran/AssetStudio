"""One model from a model website, ordered with the form of the 3D workshop or by an agent the person connected."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from ... import provider_login
from ...i18n import tr
from .. import gates, registry, website_steps
from ..types import GraphSpec, NodeSpec, StageSpec, State, WorkflowDefinition
from ..workshop_steps import _fail, picture_of


class WebsiteState(TypedDict, total=False):
    site: str
    prompt: str
    referencePath: str | None
    assetId: str
    reason: str  # what the agent says about the model: what it chose on the page, and the price


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Check what the form sent and complete it. Takes its own result too: a run is started over with its stored input."""
    given = dict(raw)
    # The entry for connected agents always sends the list. A picture goes into the picture slot: there is only one.
    if given.pop("attachments", None):
        raise _fail(tr("建模网站只收一张图片，请放进图片栏，不要当附件"))
    if unknown := sorted(set(given) - {"site", "prompt", "imageBase64", "referencePath"}):
        raise _fail(tr("不认识的输入：{names}", names=", ".join(unknown)))
    if given.get("site") not in provider_login.SITES:
        raise _fail(tr("请用 site 写明在哪个建模网站上生成，可以是：{names}", names=", ".join(provider_login.SITES)))
    picture, prompt = given.get("imageBase64") or given.get("referencePath"), str(given.get("prompt") or "").strip()
    if not (picture or prompt):
        raise _fail(tr("请写一句话描述要做什么，或者给一张参考图"))
    if why := website_steps.hindrance(store):
        raise _fail(tr("现在不能在建模网站上生成：{why}", why=why))
    return {"site": given["site"], "prompt": prompt, "referencePath": picture_of(store, picture, tr("参考图")) if picture else None}


def generate(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    picture = state.get("referencePath")
    wanted = website_steps.Task(
        # Run again by the person, this step makes another model. After a crash or a question it goes on with the same one.
        id=website_steps.task_id(ctx.run_id, "model", gates.task_id(), 1), site=state["site"],
        picture=Path(picture) if picture else None, description=state["prompt"], good="", label=ctx.records.run(ctx.run_id)["title"])
    asset_id, outcome = website_steps.generate(wanted, lambda made: made)
    return {"assetId": asset_id, "reason": outcome.reason}


def digest(state: State) -> dict[str, Any]:
    said = state.get("reason") or ""
    return {"assetId": state.get("assetId"), "passed": True, "summary": said, "reply": said, "notices": [said] if said else []}


DEFINITION = WorkflowDefinition(
    id="model_3d.website", domain="model_3d", starts="form", label=tr("用建模网站生成"),
    summary=tr("Agent 在桌面版里用你在建模网站上的账号生成一个模型"),
    graphs={"main": GraphSpec(name="main", state=WebsiteState, entry="generate", nodes=(NodeSpec(
        id="generate", label=tr("在网站上生成"), stage="make", by="paid", fn=generate, saves=tr("模型"), redo=tr("重新生成一个"),
        writes=("assetId",)),))},
    stages=(StageSpec("make", tr("制作")),), needs=(("modelWebsites",),),
    options={"site": "Required. The website to use: " + ", ".join(
        f"{site} ({row['label']})" for site, row in provider_login.SITES.items()) + "."},
    prepare=prepare, digest=digest,
)
registry.register(DEFINITION)
