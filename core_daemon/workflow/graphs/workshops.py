"""The workflows in which an agent works in a workshop: one that makes something new and one that changes what is
selected. The steps are the same everywhere (workshop_steps), the skills and checks are the workshop's own."""

from __future__ import annotations

import functools

from ...i18n import tr
from .. import registry, workshop_steps as steps
from ..types import GraphSpec, NodeSpec, StageSpec, WorkflowDefinition

STAGES = (StageSpec("make", tr("制作")), StageSpec("check", tr("检查")))
AGENT = ("agentCli",)
# The scene and the placed effects exist only in the open app window.
WINDOW = ("appWindow",)

LOOK = NodeSpec(id="look", label=tr("查看现场"), stage="make", fn=steps.look, next="make",
                saves=tr("开工前场景里已有的问题"), redo=tr("这一步"), writes=("before",))
CHECK = NodeSpec(
    id="check", label=tr("检查结果"), stage="check", fn=steps.check, review=steps.review_check, judge=steps.judge_check,
    apply=steps.apply_check, route=steps.route_check, routes=("make",), validate_decision=steps.validate_check,
    saves=tr("检查报告"), redo=tr("只重新检查，不重新制作"), reads=("made",), writes=("report", "passed"))


def _define(domain: str, name: str, label: str, summary: str, *, edit: bool = False) -> WorkflowDefinition:
    shop = steps.WORKSHOPS[domain]
    make = NodeSpec(id="make", label=tr("Agent 制作"), stage="make", by="ai", fn=steps.make, skills=shop.skills,
                    next="check", saves=tr("Agent 做出的内容和它的说明"), redo=tr("重新制作"), writes=("made",))
    looks = domain == "scene"
    return WorkflowDefinition(
        id=f"{domain}.{name}", domain=domain, starts="edit" if edit else "prompt", default=True, label=label, summary=summary,
        graphs={"main": GraphSpec(name="main", state=steps.WorkshopState, entry="look" if looks else "make",
                                  nodes=((LOOK,) if looks else ()) + (make, CHECK))},
        stages=STAGES, key_stops=frozenset({"check"}), every_stops=frozenset({"check"}), needs=(AGENT, WINDOW) if domain in ("scene", "vfx") else (AGENT,),
        prepare=functools.partial(_prepare, domain, edit), digest=functools.partial(steps.digest, domain),
    )


def _prepare(domain: str, edit: bool, store, raw):
    return steps.prepare(domain, edit=edit, store=store, raw=raw)


DEFINITIONS = (
    _define("motion", "make", tr("制作动作"), tr("Agent 用动作工坊的工具做一段新动作，再逐帧体检")),
    _define("motion", "edit", tr("修改动作"), tr("Agent 修改选中的动作，再逐帧体检"), edit=True),
    _define("sfx", "make", tr("制作音效"), tr("Agent 用音效工坊的工具合成新音效，再检测响度和杂音")),
    _define("sfx", "edit", tr("修改音效"), tr("Agent 修改选中的音效，再检测响度和杂音"), edit=True),
    _define("ui", "make", tr("设计界面"), tr("Agent 设计新的画板，再检查能否导出到各引擎")),
    _define("ui", "edit", tr("修改界面"), tr("Agent 修改选中的画板，再检查能否导出到各引擎"), edit=True),
    _define("scene", "make", tr("编排场景"), tr("Agent 在当前场景里安排角色、特效、声音和镜头，再检查能否导出")),
    _define("vfx", "edit", tr("修改特效"), tr("Agent 修改选中的特效，再检查方案是否完整"), edit=True),
    _define("model_3d", "edit", tr("修改模型"), tr("Agent 修改当前模型，再检查网格、贴图坐标和尺寸"), edit=True),
)
for _definition in DEFINITIONS:
    registry.register(_definition)
