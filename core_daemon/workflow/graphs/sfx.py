"""The SFX studio as a workflow: sound-class layering design, variant synthesis, audition, mastering and export."""

from __future__ import annotations

import math
from types import ModuleType
from typing import Any, Callable, Mapping

from ... import planner, sfx_classes, sfx_engine, sfx_layering, sfx_sources
from ...i18n import tr
from ...store import Problem
from .. import registry
from ..sfx_steps import steps
from ..sfx_steps.steps import (
    DEFAULT_VARIATIONS,
    EXPORT_FORMATS,
    JUDGE_PASS_USABLE,
    MAX_VARIATIONS,
    MIN_VARIATIONS,
    SfxState,
)
from ..types import GraphSpec, NodeSpec, StageSpec, State, WorkflowDefinition

DOMAIN = "sfx"

STAGES = (
    StageSpec("design", tr("声类分层")),
    StageSpec("synthesize", tr("合成变体")),
    StageSpec("audition", tr("试听挑版")),
    StageSpec("deliver", tr("母带导出")),
)
KEY_STOPS = frozenset({"audition"})
EVERY_STOPS = frozenset({"design", "audition", "master"})


def _node(
    module: ModuleType,
    node_id: str,
    label: str,
    stage: str,
    *,
    by: str = "program",
    saves: str = "",
    redo: str = "",
    next: str | None = None,
    routes: tuple[str, ...] = (),
    hidden: bool = False,
    fn: Callable | None = None,
    route: Callable | None = None,
    reads: tuple[str, ...] = (),
    writes: tuple[str, ...] = (),
) -> NodeSpec:
    return NodeSpec(
        id=node_id,
        label=label,
        stage=stage,
        by=by,  # type: ignore[arg-type]
        saves=saves,
        redo=redo,
        next=next,
        routes=routes,
        hidden=hidden,
        fn=fn or getattr(module, node_id),
        review=getattr(module, f"review_{node_id}", None),
        judge=getattr(module, f"judge_{node_id}", None),
        apply=getattr(module, f"apply_{node_id}", None),
        route=route or getattr(module, f"route_{node_id}", None),
        validate_decision=getattr(module, f"validate_{node_id}", None),
        reads=reads,
        writes=writes,
    )


MAIN_NODES = (
    _node(
        steps,
        "design",
        tr("声类分层设计"),
        "design",
        next="synthesize",
        saves=tr("声音类别、材质、轻重与分层方案"),
        redo=tr("这一步"),
        writes=("plan", "soundClass"),
    ),
    _node(
        steps,
        "synthesize",
        tr("合成变体"),
        "synthesize",
        next="audition",
        saves=tr("候选变体音频与技术检测结果"),
        redo=tr("重新合成这一轮变体"),
        reads=("soundClass",), writes=("variants",),
    ),
    _node(
        steps,
        "audition",
        tr("试听挑版"),
        "audition",
        next="master",
        routes=("synthesize",),
        saves=tr("各变体评分与最终挑版结果"),
        redo=tr("重新评估当前变体"),
        reads=("variants",), writes=("pickedId",),
    ),
    _node(
        steps,
        "master",
        tr("母带标准化"),
        "deliver",
        next="export",
        saves=tr("48 kHz 标准化母带音频与前后读数"),
        redo=tr("重新处理母带"),
        reads=("variants", "pickedId"), writes=("mastered",),
    ),
    _node(
        steps,
        "export",
        tr("导出 WAV/OGG"),
        "deliver",
        next=None,
        saves=tr("导出音频文件与轮换变体压缩包"),
        redo=tr("重新打包导出"),
        reads=("mastered",), writes=("exported",),
    ),
)


# ---------------------------------------------------------------------------
# Input validation & digest
# ---------------------------------------------------------------------------


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the input of `POST /workflow/runs` for domain `sfx`."""
    if not isinstance(raw, Mapping):
        raise _fail(tr("工作流输入必须是对象"))
    data = dict(raw)

    prompt = str(data.get("prompt") or "").strip()
    raw_class = str(data.get("soundClass") or "").strip()
    material = data.get("material")
    weight = data.get("weight")

    raw_source = data.get("source")
    try:
        sfx_sources.normalize_source_choice(raw_source)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    source = str(raw_source).strip().lower() if raw_source is not None and str(raw_source).strip() else None
    sfx_engine.ready(store, source)

    if raw_class:
        try:
            cid, norm_mat, norm_wt = sfx_classes.normalize(raw_class, material, weight)
        except sfx_classes.InvalidSoundSpecError as exc:
            raise _fail(str(exc)) from exc
    else:
        if not prompt:
            raise _fail(tr("请选择声音类别或描述要生成的声音"))
        try:
            planned = planner.plan_sound(prompt, store=store)
        except planner.PlannerValidationError as exc:
            raise _fail(exc.user_message) from exc
        try:
            cid, norm_mat, norm_wt = sfx_classes.normalize(
                planned["soundClass"],
                material if material is not None else planned["material"],
                weight if weight is not None else planned["weight"],
            )
        except sfx_classes.InvalidSoundSpecError as exc:
            raise _fail(str(exc)) from exc

    raw_variations = data.get("variations")
    if raw_variations is None:
        variations = DEFAULT_VARIATIONS
    else:
        if isinstance(raw_variations, bool) or not isinstance(raw_variations, int) or not (
            MIN_VARIATIONS <= raw_variations <= MAX_VARIATIONS
        ):
            raise _fail(tr("变体数量必须为 {low} 到 {high} 的整数", low=MIN_VARIATIONS, high=MAX_VARIATIONS))
        variations = raw_variations

    raw_dur = data.get("durationSec")
    duration_sec: float | None = None
    if raw_dur is not None:
        if isinstance(raw_dur, bool) or not isinstance(raw_dur, (int, float)) or not math.isfinite(float(raw_dur)):
            raise _fail(
                tr(
                    "音效时长须在 {low} 至 {high} 秒之间",
                    low=sfx_engine.MIN_DURATION_SEC,
                    high=sfx_engine.MAX_DURATION_SEC,
                )
            )
        duration_sec = float(raw_dur)
        if not (sfx_engine.MIN_DURATION_SEC <= duration_sec <= sfx_engine.MAX_DURATION_SEC):
            raise _fail(
                tr(
                    "音效时长须在 {low} 至 {high} 秒之间",
                    low=sfx_engine.MIN_DURATION_SEC,
                    high=sfx_engine.MAX_DURATION_SEC,
                )
            )

    raw_seed = data.get("seed")
    seed: int | None = None
    if raw_seed is not None:
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise _fail(tr("随机种子必须是整数"))
        seed = raw_seed

    raw_category = data.get("category")
    if raw_category is None or raw_category == "":
        category = "ambient" if sfx_classes.is_loop(cid) else "sfx"
    else:
        category = str(raw_category)
        if category not in sfx_engine.CATEGORIES:
            raise _fail(tr("无效的音效分类：{category}", category=category[:32]))

    raw_format = data.get("format")
    fmt = "wav" if raw_format is None or raw_format == "" else str(raw_format).strip().lower()
    if fmt not in EXPORT_FORMATS:
        raise _fail(tr("导出格式只能是 wav 或 ogg"))

    raw_params = data.get("params")
    if raw_params is not None and not isinstance(raw_params, Mapping):
        raise _fail(tr("音效参数必须是对象"))
    try:
        params = sfx_layering.clamp_params(dict(raw_params) if isinstance(raw_params, Mapping) else None)
    except ValueError as exc:
        raise _fail(str(exc)) from exc

    raw_layers = data.get("layers")
    if raw_layers is not None and not isinstance(raw_layers, Mapping):
        raise _fail(tr("分层覆写配置必须是对象"))
    layers = dict(raw_layers) if isinstance(raw_layers, Mapping) else None
    if source or raw_class:  # what a model planned can still be changed at the plan
        sfx_engine.check_sources(source, cid, norm_mat, norm_wt, layers=layers, params=params)

    name = str(data.get("name") or "").strip()[:64] or sfx_classes.label(cid)
    data.update(
        prompt=prompt,
        soundClass=cid,
        material=norm_mat,
        weight=norm_wt,
        name=name,
        category=category,
        variations=variations,
        durationSec=duration_sec,
        seed=seed,
        params=params,
        layers=layers,
        format=fmt,
        source=source,
        exportAll=bool(data.get("exportAll", False)),
    )
    return data


def unmet_reasons(state: State) -> list[str]:
    reasons: list[str] = []
    history = state.get("history") or []
    if any(h.get("node") == "audition" and h.get("decision") == "cap_reached" for h in history):
        reasons.append(tr("已达到最大返工次数，按最佳变体交付"))
    picked = state.get("pickedVariant") or {}
    scores = picked.get("scores") or {}
    if scores and scores.get("gatePass") is False:
        codes = [steps._failure_label(str(c)) for c in (scores.get("failures") or [])]
        reasons.append(tr("候选变体未通过技术检查（{codes}）", codes="、".join(codes) or tr("技术缺陷")))
    usable = scores.get("usable")
    if usable is not None and float(usable) < JUDGE_PASS_USABLE:
        reasons.append(tr("听感可用度 {score} 分，低于 {bar} 分门槛", score=usable, bar=JUDGE_PASS_USABLE))
    master_gate = (state.get("mastered") or {}).get("gate") or {}
    if master_gate and master_gate.get("pass") is False:
        reasons.append(tr("母带标准化结果未通过技术检查"))
    return reasons or [tr("没有达到质量门槛，详情见没把握清单")]


def digest(state: State) -> dict[str, Any]:
    mastered = state.get("mastered") or {}
    exported = state.get("exported") or {}
    asset_id = exported.get("assetId") or mastered.get("audioId") or state.get("pickedId")
    passed = bool(state.get("passed", True))
    sound_class = str(state.get("soundClass") or mastered.get("soundClass") or "")
    class_label = (
        sfx_classes.label(sound_class) if sound_class in sfx_classes.SOUND_CLASSES else (sound_class or tr("音效"))
    )
    name = str(state.get("name") or mastered.get("name") or "").strip() or class_label
    fmt = str(exported.get("format") or state.get("format") or "wav").upper()
    summary = tr("{name}（{cls}，{fmt}）", name=name, cls=class_label, fmt=fmt)
    if not passed:
        summary += tr("（未达标）")
    out: dict[str, Any] = {
        "assetId": asset_id,
        "summary": summary,
        "passed": passed,
        "soundClass": sound_class,
        "format": fmt.lower(),
        "zipPath": exported.get("zipPath"),
        "filePath": exported.get("filePath"),
        "mastered": mastered or None,
    }
    if not passed:
        out["reasons"] = unmet_reasons(state)
    return out


# ---------------------------------------------------------------------------
# Workflow definition & registration
# ---------------------------------------------------------------------------


DEFINITION = WorkflowDefinition(
    id="sfx.standard",
    domain=DOMAIN,
    starts="action",
    default=True,
    label=tr("音效挑选与母带"),
    graphs={"main": GraphSpec(name="main", state=SfxState, entry="design", nodes=MAIN_NODES)},
    stages=STAGES,
    key_stops=KEY_STOPS,
    every_stops=EVERY_STOPS,
    prepare=prepare,
    digest=digest,
)

registry.register(DEFINITION)
