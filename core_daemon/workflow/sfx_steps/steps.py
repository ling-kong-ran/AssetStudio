"""Workflow nodes for the SFX studio: design, synthesize, audition, master and export.

Every node wraps existing functions in `sfx_classes`, `sfx_layering`, `sfx_procedural`, `sfx_sources`,
`sfx_quality`, `sfx_judge`, `sfx_master` and `sfx_engine` without re-implementing DSP or mastering logic.
Judges are pure functions of state (no context, no IO); rework loops are capped in `apply_audition` via
`ctx.policy()["maxRework"]`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import operator
import shutil
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, TypedDict

from ... import planner, sfx_classes, sfx_engine, sfx_judge, sfx_layering, sfx_master, sfx_procedural, sfx_quality, sfx_sources
from ...i18n import tr
from ...store import Problem
from .. import gates
from ..types import InterruptRequest, ResumeDecision, State

logger = logging.getLogger(__name__)

DEFAULT_VARIATIONS = 3
MIN_VARIATIONS = 1
MAX_VARIATIONS = 4
DEFAULT_MAX_REWORK = 2
EXPORT_FORMATS: tuple[str, ...] = ("wav", "ogg")

# The listening judge's own scale: "5 is a passable stock sound" (sfx_judge.PROMPT); a test keeps them in step.
JUDGE_PASS_USABLE = 5

def _failure_label(code: str) -> str:
    labels = {
        "silent": lambda: tr("静音"),
        "dc": lambda: tr("直流偏移"),
        "truePeak": lambda: tr("真峰值超限"),
        "clipped": lambda: tr("削波失真"),
        "tail": lambda: tr("尾音未衰减干净"),
        "leadSilence": lambda: tr("开头静音过长"),
        "monoLoss": lambda: tr("单声道折叠损耗过大"),
        "events": lambda: tr("触发事件数不符"),
        "length": lambda: tr("时长超出类别范围"),
        "loudness": lambda: tr("响度偏离目标"),
        "loopSeam": lambda: tr("循环接缝不平滑"),
    }
    return labels[code]() if code in labels else code


class SfxVariant(TypedDict, total=False):
    id: str
    variation: int
    name: str
    soundClass: str
    material: str
    weight: str
    engine: str
    source: str
    seed: int
    durationSec: float
    sampleRate: int
    audioPath: str
    audioUrl: str
    gate: dict[str, Any]
    judge: dict[str, Any] | None
    judgeChecked: bool
    scores: dict[str, Any]
    warnings: list[str]
    layers: list[dict[str, Any]]


class SfxState(TypedDict, total=False):
    # Input
    prompt: str
    soundClass: str
    material: str
    weight: str
    name: str
    category: str
    variations: int
    durationSec: float | None
    seed: int | None
    params: dict[str, float]
    layers: dict[str, Any] | None
    source: str | None
    format: Literal["wav", "ogg"]
    exportAll: bool

    # Design
    plan: dict[str, Any]

    # Synthesis & Audition
    round: int
    reworkCount: int
    feedback: str | None
    variants: list[SfxVariant]
    recommendedId: str | None
    bestVariant: SfxVariant | None
    pickedId: str | None
    pickedVariant: SfxVariant | None

    # Mastering & Export
    mastered: dict[str, Any]
    exported: dict[str, Any]

    # Outcome & Audit
    passed: bool
    history: Annotated[list[dict[str, Any]], operator.add]


# ---------------------------------------------------------------------------
# Pure scoring, ranking & validation helpers
# ---------------------------------------------------------------------------


def _safe_stem(name: str) -> str:
    return sfx_master.round_robin_names(name or "sfx", 1)[0].removesuffix("_01") or "sfx"


def _resolve_class_spec(state: Mapping[str, Any], *, store: Any = None) -> tuple[str, str, str]:
    raw_class = str(state.get("soundClass") or "").strip()
    prompt = str(state.get("prompt") or "").strip()
    material = state.get("material")
    weight = state.get("weight")
    if not raw_class:
        if not prompt:
            raise Problem(422, tr("请选择声音类别或描述要生成的声音"), code="WORKFLOW_BAD_INPUT")
        try:
            planned = planner.plan_sound(prompt, store=store)
        except planner.PlannerValidationError as exc:
            raise Problem(422, exc.user_message, code="WORKFLOW_BAD_INPUT") from exc
        raw_class = planned["soundClass"]
        material = material if material is not None else planned["material"]
        weight = weight if weight is not None else planned["weight"]
    try:
        return sfx_classes.normalize(raw_class, material, weight)
    except sfx_classes.InvalidSoundSpecError as exc:
        raise Problem(422, str(exc), code="WORKFLOW_BAD_INPUT") from exc


def _valid_judge_score(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    if not all(
        isinstance(raw.get(k), (int, float)) and not isinstance(raw.get(k), bool) and 1 <= float(raw[k]) <= 10
        for k in sfx_judge.SCORES
    ):
        return None
    out: dict[str, Any] = {k: int(raw[k]) if isinstance(raw[k], int) else float(raw[k]) for k in sfx_judge.SCORES}
    out["defects"] = [str(d)[:200] for d in (raw.get("defects") or []) if isinstance(d, str)][:3]
    out["heard"] = str(raw.get("heard") or "")[:300]
    return out


def _extract_judge_score(rec: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read the listening judge score attached by `sfx_sources.select` during `sfx_engine.synthesize`."""
    sel_info = rec.get("selection")
    if not isinstance(sel_info, Mapping):
        return None
    cands = sel_info.get("candidates")
    if not isinstance(cands, list) or not cands:
        return None
    order = (sel_info.get("selection") or {}).get("order") or []
    chosen_source = str(order[0]) if order else str(rec.get("source") or "").removeprefix("sfx_")
    for cand in cands:
        if isinstance(cand, Mapping) and cand.get("source") == chosen_source:
            parsed = _valid_judge_score(cand.get("judge"))
            if parsed is not None:
                return parsed
    for cand in cands:
        if isinstance(cand, Mapping):
            parsed = _valid_judge_score(cand.get("judge"))
            if parsed is not None:
                return parsed
    return None


def _build_scores(gate: Mapping[str, Any] | None, judge: Mapping[str, Any] | None) -> dict[str, Any]:
    """Combine `sfx_quality` gate results and optional `sfx_judge` listening scores."""
    g = dict(gate or {})
    failures = list(g.get("failures") or [])
    gate_pass = bool(g.get("pass"))
    j = _valid_judge_score(judge)
    usable = float(j["usable"]) if j is not None else None
    meets_bar = gate_pass and (usable is None or usable >= JUDGE_PASS_USABLE)
    return {
        "gatePass": gate_pass,
        "failureCount": len(failures),
        "failures": [str(f.get("code")) if isinstance(f, Mapping) else str(f) for f in failures],
        "measures": dict(g.get("measures") or {}),
        "judge": j,
        "usable": usable,
        "meetsBar": meets_bar,
    }


def _variant_meets_bar(variant: Mapping[str, Any]) -> bool:
    scores = variant.get("scores")
    if isinstance(scores, Mapping) and "meetsBar" in scores:
        return bool(scores["meetsBar"])
    gate = variant.get("gate") if isinstance(variant.get("gate"), Mapping) else {}
    judge = (
        scores.get("judge")
        if isinstance(scores, Mapping) and isinstance(scores.get("judge"), Mapping)
        else variant.get("judge")
    )
    return bool(_build_scores(gate, judge if isinstance(judge, Mapping) else None)["meetsBar"])


def _variant_sort_key(variant: Mapping[str, Any], index: int) -> tuple[Any, ...]:
    """Lower tuple = better variant: meets bar, technical gate pass, fewest failures, highest judge score."""
    scores = variant.get("scores") if isinstance(variant.get("scores"), Mapping) else {}
    gate = variant.get("gate") if isinstance(variant.get("gate"), Mapping) else {}
    gate_pass = bool(scores["gatePass"] if "gatePass" in scores else gate.get("pass"))
    failures = scores.get("failures") if "failures" in scores else (gate.get("failures") or [])
    failure_count = len(failures) if isinstance(failures, list) else int(scores.get("failureCount") or 0)
    judge = _valid_judge_score(scores.get("judge") if "judge" in scores else variant.get("judge"))
    if judge is not None:
        usable = float(judge["usable"])
        avg = sum(float(judge[k]) for k in sfx_judge.SCORES) / len(sfx_judge.SCORES)
    else:
        usable = -1.0
        avg = -1.0
    meets = _variant_meets_bar(variant)
    return (not meets, not gate_pass, failure_count, -usable, -avg, index)


def _best_variant(variants: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not variants:
        return None
    best_idx = min(range(len(variants)), key=lambda i: _variant_sort_key(variants[i], i))
    return variants[best_idx]


def _failure_codes(variant: Mapping[str, Any] | None) -> list[str]:
    if not variant:
        return []
    scores = variant.get("scores") if isinstance(variant.get("scores"), Mapping) else {}
    if isinstance(scores.get("failures"), list):
        return [str(c) for c in scores["failures"]]
    gate = variant.get("gate") if isinstance(variant.get("gate"), Mapping) else {}
    return [str(f.get("code")) if isinstance(f, Mapping) else str(f) for f in (gate.get("failures") or [])]


def _failure_note(variant: Mapping[str, Any] | None) -> str:
    """Concise English description of why a variant missed the quality bar (for logs/revise notes)."""
    if not variant:
        return "no variants produced"
    parts: list[str] = []
    codes = _failure_codes(variant)
    if codes:
        parts.append("gate failures: " + ", ".join(codes))
    scores = variant.get("scores") if isinstance(variant.get("scores"), Mapping) else {}
    judge = _valid_judge_score(scores.get("judge") if "judge" in scores else variant.get("judge"))
    if judge is not None and float(judge["usable"]) < JUDGE_PASS_USABLE:
        parts.append(f"listening usable {judge['usable']}/10 < {JUDGE_PASS_USABLE}")
        if judge.get("defects"):
            parts.append("; ".join(judge["defects"]))
    return "; ".join(parts) or "quality bar not met"


def _failure_detail_zh(variant: Mapping[str, Any] | None) -> str:
    if not variant:
        return tr("没有生成可用变体")
    parts: list[str] = []
    codes = _failure_codes(variant)
    if codes:
        names = [_failure_label(code) for code in codes]
        parts.append(tr("技术检查未过：{names}", names="、".join(names)))
    scores = variant.get("scores") if isinstance(variant.get("scores"), Mapping) else {}
    judge = _valid_judge_score(scores.get("judge") if "judge" in scores else variant.get("judge"))
    if judge is not None and float(judge["usable"]) < JUDGE_PASS_USABLE:
        parts.append(tr("听感可用度 {score} 分（需不低于 {bar} 分）", score=judge["usable"], bar=JUDGE_PASS_USABLE))
    return "；".join(parts) if parts else tr("未达到质量门槛")


def _build_plan(
    cid: str,
    mat: str,
    wt: str,
    params: dict[str, float],
    variations: int,
    fmt: str,
) -> dict[str, Any]:
    cls_info = sfx_classes.SOUND_CLASSES[cid]
    layering_spec = sfx_layering.recipe(cid, mat, wt)
    try:
        procedural_recipe: str | None = sfx_procedural.recipe_for(cid, mat, wt)
    except sfx_procedural.UnsupportedRecipeError:
        procedural_recipe = None
    return {
        "soundClass": cid,
        "classLabel": sfx_classes.label(cid),
        "material": mat,
        "weight": wt,
        "loop": bool(cls_info.get("loop")),
        "mono": bool(cls_info.get("mono")),
        "reverb": bool(cls_info.get("reverb")),
        "targetLoudnessLufs": cls_info["loudness"],
        "lengthRangeSec": list(cls_info["length"]),
        "expectedEvents": cls_info["events"],
        "availableMaterials": list(cls_info["materials"]),
        "proceduralRecipe": procedural_recipe,
        "proceduralLayers": list(sfx_procedural.LAYER_NAMES),
        "layerPlan": [
            {
                "role": str(layer["role"]),
                "gainDb": float(layer["gainDb"]),
                "offsetMs": float(layer["offsetMs"]),
                "required": bool(layer["required"]),
            }
            for layer in layering_spec["layers"]
        ],
        "enabledSources": list(sfx_engine.enabled_sources()),
        "variations": variations,
        "params": dict(params),
        "format": fmt,
    }


def _knob_range(knob: str) -> dict[str, float]:
    low, high = sfx_layering.PARAM_LIMITS[knob]
    return {"min": low, "max": high}


def _apply_form_tweaks(state: Mapping[str, Any], form_values: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and apply optional user form overrides to sound class, knobs, duration, variations and format."""
    if not isinstance(form_values, Mapping) or not form_values:
        return {}
    update: dict[str, Any] = {}
    raw_wt = form_values.get("weight")
    wt_is_category = isinstance(raw_wt, str) and raw_wt in sfx_classes.WEIGHTS
    cid = str(form_values.get("soundClass") or state.get("soundClass") or "").strip()
    mat = form_values.get("material") if "material" in form_values else state.get("material")
    wt = raw_wt if wt_is_category else state.get("weight")
    if "soundClass" in form_values or "material" in form_values or wt_is_category:
        try:
            cid, norm_mat, norm_wt = sfx_classes.normalize(cid, mat, wt)
        except sfx_classes.InvalidSoundSpecError as exc:
            raise Problem(422, str(exc), code="WORKFLOW_BAD_INPUT") from exc
        update.update(soundClass=cid, material=norm_mat, weight=norm_wt)
        if state.get("category") != "voice":
            update["category"] = "ambient" if sfx_classes.is_loop(cid) else "sfx"

    try:
        base_params = dict(sfx_layering.clamp_params(state.get("params")))
    except ValueError as exc:
        raise Problem(422, str(exc), code="WORKFLOW_BAD_INPUT") from exc
    if isinstance(form_values.get("params"), Mapping):
        base_params.update(form_values["params"])
    knob_changed = isinstance(form_values.get("params"), Mapping)
    for knob in sfx_layering.DEFAULT_PARAMS:
        if knob in form_values and form_values[knob] is not None:
            if knob == "weight" and wt_is_category:
                continue
            base_params[knob] = form_values[knob]
            knob_changed = True
    if knob_changed:
        try:
            update["params"] = sfx_layering.clamp_params(base_params)
        except ValueError as exc:
            raise Problem(422, str(exc), code="WORKFLOW_BAD_INPUT") from exc

    if "variations" in form_values and form_values["variations"] is not None:
        raw_v = form_values["variations"]
        if (
            isinstance(raw_v, bool)
            or not isinstance(raw_v, (int, float))
            or not (MIN_VARIATIONS <= int(raw_v) <= MAX_VARIATIONS)
        ):
            raise Problem(
                422,
                tr("变体数量必须为 {low} 到 {high} 的整数", low=MIN_VARIATIONS, high=MAX_VARIATIONS),
                code="WORKFLOW_BAD_INPUT",
            )
        update["variations"] = int(raw_v)

    if "durationSec" in form_values:
        raw_d = form_values["durationSec"]
        if raw_d is None or raw_d == "":
            update["durationSec"] = None
        else:
            if isinstance(raw_d, bool) or not isinstance(raw_d, (int, float)) or not math.isfinite(float(raw_d)):
                raise Problem(
                    422,
                    tr(
                        "音效时长须在 {low} 至 {high} 秒之间",
                        low=sfx_engine.MIN_DURATION_SEC,
                        high=sfx_engine.MAX_DURATION_SEC,
                    ),
                    code="WORKFLOW_BAD_INPUT",
                )
            dur = float(raw_d)
            if not (sfx_engine.MIN_DURATION_SEC <= dur <= sfx_engine.MAX_DURATION_SEC):
                raise Problem(
                    422,
                    tr(
                        "音效时长须在 {low} 至 {high} 秒之间",
                        low=sfx_engine.MIN_DURATION_SEC,
                        high=sfx_engine.MAX_DURATION_SEC,
                    ),
                    code="WORKFLOW_BAD_INPUT",
                )
            update["durationSec"] = dur

    if "format" in form_values and form_values["format"] is not None:
        fmt = str(form_values["format"]).strip().lower()
        if fmt not in EXPORT_FORMATS:
            raise Problem(422, tr("导出格式只能是 wav 或 ogg"), code="WORKFLOW_BAD_INPUT")
        update["format"] = fmt

    if "name" in form_values and isinstance(form_values["name"], str) and form_values["name"].strip():
        update["name"] = form_values["name"].strip()[:64]

    if "layers" in form_values and isinstance(form_values["layers"], Mapping):
        update["layers"] = dict(form_values["layers"])

    return update


def _resolve_picked_variant(
    variants: list[dict[str, Any]],
    decision: ResumeDecision,
    recommended_id: str | None,
) -> dict[str, Any]:
    """Select the chosen variant from `itemDecisions[id].pick`, `formValues.pickedId`, `accept`, or best score."""
    by_id = {str(v["id"]): v for v in variants}
    item_decisions = decision.get("itemDecisions") or {}
    if isinstance(item_decisions, Mapping):
        picked_ids = [
            str(vid)
            for vid, info in item_decisions.items()
            if isinstance(info, Mapping) and info.get("pick") is True
        ]
        if picked_ids:
            unknown = [vid for vid in picked_ids if vid not in by_id]
            if unknown:
                raise Problem(422, tr("找不到所选的音效变体"), code="WORKFLOW_BAD_SELECTION")
            return by_id[picked_ids[0]]

    form_pick = (decision.get("formValues") or {}).get("pickedId")
    if form_pick is not None:
        key = str(form_pick)
        if key not in by_id:
            raise Problem(422, tr("找不到所选的音效变体"), code="WORKFLOW_BAD_SELECTION")
        return by_id[key]

    if isinstance(item_decisions, Mapping) and item_decisions:
        accepted = [
            v
            for v in variants
            if isinstance(item_decisions.get(str(v["id"])), Mapping)
            and item_decisions[str(v["id"])].get("accept") is True
        ]
        rejected = [
            v
            for v in variants
            if isinstance(item_decisions.get(str(v["id"])), Mapping)
            and item_decisions[str(v["id"])].get("accept") is False
        ]
        if accepted and rejected:
            chosen = _best_variant(accepted)
            if chosen is not None:
                return chosen

    if recommended_id and str(recommended_id) in by_id:
        return by_id[str(recommended_id)]
    best = _best_variant(variants)
    if best is None:
        raise Problem(422, tr("没有可供选用的音效变体"), code="WORKFLOW_NO_VARIANTS")
    return best


def _collect_revise_note(decision: ResumeDecision) -> str:
    notes: list[str] = []
    if decision.get("note") and str(decision["note"]).strip():
        notes.append(str(decision["note"]).strip())
    for vid, info in (decision.get("itemDecisions") or {}).items():
        if isinstance(info, Mapping) and info.get("note") and str(info["note"]).strip():
            notes.append(f"{vid}: {str(info['note']).strip()}")
    return "；".join(notes)


# ---------------------------------------------------------------------------
# Node 1: design — sound class & layering plan
# ---------------------------------------------------------------------------


def design(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    ctx.check_cancelled()
    cid, mat, wt = _resolve_class_spec(state, store=ctx.store)
    params = sfx_layering.clamp_params(state.get("params"))
    variations = max(MIN_VARIATIONS, min(MAX_VARIATIONS, int(state.get("variations") or DEFAULT_VARIATIONS)))
    raw_fmt = state.get("format")
    fmt = "wav" if raw_fmt is None or raw_fmt == "" else str(raw_fmt).strip().lower()
    if fmt not in EXPORT_FORMATS:
        raise Problem(422, tr("导出格式只能是 wav 或 ogg"), code="WORKFLOW_BAD_INPUT")
    loop = sfx_classes.is_loop(cid)
    category = state.get("category") if state.get("category") in sfx_engine.CATEGORIES else ("ambient" if loop else "sfx")
    name = str(state.get("name") or "").strip()[:64] or sfx_classes.label(cid)
    plan = _build_plan(cid, mat, wt, params, variations, fmt)

    out_dir = ctx.new_dir()
    (out_dir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    ctx.log(
        f"design: class={cid} material={mat or '-'} weight={wt} variations={variations} "
        f"sources={plan['enabledSources']} format={fmt}"
    )
    return {
        "soundClass": cid,
        "material": mat,
        "weight": wt,
        "name": name,
        "category": category,
        "variations": variations,
        "params": params,
        "format": fmt,
        "plan": plan,
        "round": int(state.get("round") or 0),
        "reworkCount": int(state.get("reworkCount") or 0),
        "history": [{"node": "design", "soundClass": cid, "material": mat, "weight": wt, "variations": variations}],
    }


def review_design(state: State) -> InterruptRequest:
    plan = state.get("plan") or {}
    cid = str(state.get("soundClass") or plan.get("soundClass") or "").strip()
    mat = str(state.get("material") or plan.get("material") or "")
    wt = str(state.get("weight") or plan.get("weight") or "")
    params = sfx_layering.clamp_params(state.get("params"))
    variations = int(state.get("variations") or DEFAULT_VARIATIONS)
    fmt = str(state.get("format") or "wav")
    class_label = sfx_classes.label(cid) if cid in sfx_classes.SOUND_CLASSES else cid
    available_materials = list(sfx_classes.SOUND_CLASSES[cid]["materials"]) if cid in sfx_classes.SOUND_CLASSES else []

    items = [
        {
            "id": f"layer_{i}_{layer['role']}",
            "label": str(layer["role"]),
            "status": "pending",
            "meta": {
                "tag": tr("{gain} dB · 偏移 {offset} ms", gain=layer["gainDb"], offset=layer["offsetMs"]),
                "required": layer.get("required", False),
            },
        }
        for i, layer in enumerate(plan.get("layerPlan") or [])
    ]
    fields = [
        {
            "id": "soundClass",
            "label": tr("声音类别"),
            "type": "select",
            "value": cid,
            "options": [{"id": c["id"], "label": c["label"]} for c in sfx_classes.list_classes()],
        },
        {
            "id": "material",
            "label": tr("材质"),
            "type": "select",
            "value": mat,
            "options": [{"id": m, "label": m} for m in available_materials],
        },
        {
            "id": "weight",
            "label": tr("轻重体量"),
            "type": "select",
            "value": wt,
            "options": [
                {"id": "light", "label": tr("轻")},
                {"id": "medium", "label": tr("中")},
                {"id": "heavy", "label": tr("重")},
            ],
        },
        {"id": "variations", "label": tr("变体数量"), "type": "number", "value": variations,
         "min": MIN_VARIATIONS, "max": MAX_VARIATIONS, "step": 1},
        {"id": "brightness", "label": tr("明亮度"), "type": "number", "value": params["brightness"],
         **_knob_range("brightness")},
        {"id": "tightness", "label": tr("紧凑度"), "type": "number", "value": params["tightness"],
         **_knob_range("tightness")},
        {"id": "distance", "label": tr("空间距离"), "type": "number", "value": params["distance"],
         **_knob_range("distance")},
        {
            "id": "format",
            "label": tr("导出格式"),
            "type": "segment",
            "value": fmt,
            "options": [{"id": "wav", "label": "WAV"}, {"id": "ogg", "label": "OGG"}],
        },
    ]
    return {
        "kind": "form_confirm",
        "title": tr("确认声类分层设计方案"),
        "summary": tr(
            "类别「{cls}」· 材质 {mat} · 计划合成 {n} 个变体（目标响度 {lufs} LUFS）",
            cls=class_label,
            mat=mat or tr("默认"),
            n=variations,
            lufs=plan.get("targetLoudnessLufs", -18.0),
        ),
        "items": items,
        "assetId": None,
        "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("按此方案合成"), "style": "primary"},
            {"action": "abort", "label": tr("放弃"), "style": "danger"},
        ],
        "data": {"fields": fields, "itemsLabel": tr("分层结构"), "plan": plan},
    }


def judge_design(state: State) -> ResumeDecision:
    return {"action": "approve"}


def apply_design(state: State, decision: ResumeDecision) -> dict[str, Any] | None:
    tweaks = _apply_form_tweaks(state, decision.get("formValues"))
    if not tweaks:
        return {"history": [{"node": "design", "decision": "approve"}]}
    merged = {**state, **tweaks}
    cid, mat, wt = _resolve_class_spec(merged)
    params = sfx_layering.clamp_params(merged.get("params"))
    variations = int(merged.get("variations") or DEFAULT_VARIATIONS)
    fmt = str(merged.get("format") or "wav")
    tweaks["plan"] = _build_plan(cid, mat, wt, params, variations, fmt)
    tweaks["history"] = [{"node": "design", "decision": "approve", "edited": sorted(tweaks.keys())}]
    return tweaks


# ---------------------------------------------------------------------------
# Node 2: synthesize — generate N round-robin candidate variants
# ---------------------------------------------------------------------------


def _compact_layers(layers: Any) -> list[dict[str, Any]]:
    if not isinstance(layers, list):
        return []
    out: list[dict[str, Any]] = []
    for layer in layers:
        if not isinstance(layer, Mapping):
            continue
        out.append({
            "role": str(layer.get("role") or ""),
            "gainDb": layer.get("gainDb"),
            "offsetMs": layer.get("offsetMs"),
            "source": str(layer.get("source") or ""),
        })
    return out


def synthesize(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    ctx.check_cancelled()

    sound_class, material, weight = _resolve_class_spec(state, store=ctx.store)
    prompt = str(state.get("prompt") or "").strip()
    feedback = str(state.get("feedback") or "").strip()
    description = f"{prompt} ({feedback})" if prompt and feedback else (prompt or feedback)
    variations = max(MIN_VARIATIONS, min(MAX_VARIATIONS, int(state.get("variations") or DEFAULT_VARIATIONS)))
    params = sfx_layering.clamp_params(state.get("params"))
    layers = state.get("layers")
    duration_sec = state.get("durationSec")
    category = state.get("category") if state.get("category") in sfx_engine.CATEGORIES else None
    name = str(state.get("name") or "").strip() or None
    source = state.get("source")
    round_no = int(state.get("round") or 0)
    base_seed = state.get("seed")
    effective_seed = ((int(base_seed) + round_no * 101) & 0x7FFFFFFF) if base_seed is not None else None

    judge_fn, judge_error = sfx_judge.resolve(ctx.store)
    judge_enabled = judge_fn is not None
    if judge_error:
        ctx.log(f"synthesize: listening judge error ({judge_error}); continuing unjudged")
    synth_kwargs: dict[str, Any] = {
        "params": params,
        "layers": layers,
        "seed": effective_seed,
        "variations": variations,
        "name": name,
        "duration_sec": duration_sec,
        "category": category,
        "source": source,
    }
    ctx.tool("sfx_synthesize", f"{sound_class} x{variations} (round {round_no + 1})")

    def _run_synthesize() -> dict[str, Any]:
        return sfx_engine.synthesize(
            ctx.store,
            sound_class=sound_class,
            material=material,
            weight=weight,
            description=description,
            **synth_kwargs,
        )

    if judge_enabled:
        once_payload = json.dumps(
            {
                "round": round_no,
                "soundClass": sound_class,
                "material": material,
                "weight": weight,
                "description": description,
                "variations": variations,
                "seed": effective_seed,
                "params": params,
                "durationSec": duration_sec,
                "source": source,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        once_key = f"sfx_synth:{hashlib.sha256(once_payload.encode('utf-8')).hexdigest()[:20]}"
        try:
            res = ctx.once(once_key, _run_synthesize)
        except gates.Unsure:
            res = _run_synthesize()
            ctx.records.once_done(ctx.run_id, once_key, res)
    else:
        res = _run_synthesize()

    ctx.check_cancelled()
    out_dir = ctx.new_dir()
    raw_takes = list(res.get("variations") or ([res["audio"]] if res.get("audio") else []))
    variants: list[SfxVariant] = []
    for idx, rec in enumerate(raw_takes):
        ctx.check_cancelled()
        aid = str(rec["id"])
        src_wav = sfx_engine.audio_path(ctx.store, aid)
        dst_wav = out_dir / f"variant_{idx + 1:02d}_{aid}.wav"
        shutil.copyfile(src_wav, dst_wav)
        gate = rec.get("gate") if isinstance(rec.get("gate"), dict) else {}
        judge_score = _extract_judge_score(rec)
        scores = _build_scores(gate, judge_score)
        variants.append({
            "id": aid,
            "variation": idx,
            "name": str(rec.get("name") or f"#{idx + 1}"),
            "soundClass": str(rec.get("soundClass") or sound_class),
            "material": str(rec.get("material") if rec.get("material") is not None else material),
            "weight": str(rec.get("weight") or weight),
            "engine": str(rec.get("engine") or ""),
            "source": str(rec.get("source") or ""),
            "seed": int(rec.get("seed") or 0),
            "durationSec": float(rec.get("durationSec") or 0.0),
            "sampleRate": int(rec.get("sampleRate") or sfx_engine.SAMPLE_RATE),
            "audioPath": str(dst_wav),
            "audioUrl": str(rec.get("fileRoute") or f"/production/sfx/file/{aid}"),
            "gate": gate,
            "judge": judge_score,
            "judgeChecked": judge_enabled,
            "scores": scores,
            "warnings": list(rec.get("warnings") or []),
            "layers": _compact_layers(rec.get("layers")),
        })

    resolved_class = variants[0]["soundClass"] if variants else sound_class
    resolved_mat = variants[0]["material"] if variants else material
    resolved_wt = variants[0]["weight"] if variants else weight
    ctx.log(f"synthesize: round={round_no + 1} produced {len(variants)} variants ({[v['id'] for v in variants]})")
    return {
        "soundClass": resolved_class,
        "material": resolved_mat,
        "weight": resolved_wt,
        "variants": variants,
        "round": round_no + 1,
        "history": [
            {
                "node": "synthesize",
                "round": round_no + 1,
                "count": len(variants),
                "ids": [v["id"] for v in variants],
            }
        ],
    }


def review_synthesize(state: State) -> InterruptRequest:
    variants = list(state.get("variants") or [])
    items = [
        {
            "id": str(v["id"]),
            "label": str(v.get("name") or v["id"]),
            "status": "pending" if _variant_meets_bar(v) else "warning",
            "meta": {
                "audioPath": v.get("audioPath") or "",
                "audioUrl": v.get("audioUrl") or "",
                "scores": v.get("scores") or _build_scores(v.get("gate"), v.get("judge")),
            },
        }
        for v in variants
    ]
    return {
        "kind": "audio_review",
        "title": tr("已合成音效变体"),
        "summary": tr("第 {round} 轮共合成 {n} 个变体", round=int(state.get("round") or 1), n=len(items)),
        "items": items,
        "assetId": items[0]["id"] if items else None,
        "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("进入试听挑版"), "style": "primary"},
            {"action": "abort", "label": tr("放弃"), "style": "danger"},
        ],
        "data": {"round": int(state.get("round") or 1)},
    }


def judge_synthesize(state: State) -> ResumeDecision:
    return {"action": "approve"}


# ---------------------------------------------------------------------------
# Node 3: audition — quality/listening evaluation & audio_review key stop
# ---------------------------------------------------------------------------


def _run_judge_once(
    ctx: Any, variants: list[dict[str, Any]], want: str, round_no: int
) -> tuple[list[dict[str, Any] | None], str | None]:
    judge_fn, resolve_err = sfx_judge.resolve(ctx.store)
    if judge_fn is None:
        return [None] * len(variants), resolve_err
    key_basis = f"{round_no}|{want}|" + ",".join(str(v["id"]) for v in variants)
    once_key = f"sfx_judge:{hashlib.sha256(key_basis.encode('utf-8')).hexdigest()[:20]}"

    def _invoke() -> dict[str, Any]:
        cands: list[dict[str, Any]] = []
        for v in variants:
            x, sr = sfx_master.read_wav(v["audioPath"])
            cands.append({
                "wav": sfx_master.encode_wav(x, sr, 16),
                "source": str(v.get("source") or ""),
                "soundClass": str(v.get("soundClass") or ""),
            })
        try:
            got = judge_fn(cands, want)
        except Exception as exc:
            logger.warning("sfx listening judge failed", exc_info=True)
            return {"scores": [None] * len(variants), "error": f"{type(exc).__name__}: {exc}"}
        if not isinstance(got, list) or len(got) != len(variants):
            return {"scores": [None] * len(variants), "error": "judge returned malformed score list"}
        return {"scores": [_valid_judge_score(item) for item in got], "error": None}

    ctx.tool("sfx_judge", f"{len(variants)} variants (round {round_no})")
    try:
        res = ctx.once(once_key, _invoke)
    except gates.Unsure:
        res = _invoke()
        ctx.records.once_done(ctx.run_id, once_key, res)
    if isinstance(res, list):
        return res, None
    return list(res.get("scores") or [None] * len(variants)), res.get("error")


def audition(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    ctx.check_cancelled()

    raw_variants = [dict(v) for v in (state.get("variants") or [])]
    if not raw_variants:
        raise Problem(422, tr("没有可供试听的音效变体"), code="WORKFLOW_NO_VARIANTS")

    raw_class = str(state.get("soundClass") or raw_variants[0].get("soundClass") or "").strip()
    try:
        sound_class = sfx_classes.validate_class(raw_class)
    except sfx_classes.InvalidSoundSpecError as exc:
        raise Problem(422, str(exc), code="WORKFLOW_BAD_INPUT") from exc
    prompt = str(state.get("prompt") or "").strip()
    feedback = str(state.get("feedback") or "").strip()
    fallback_want = f"{sound_class} {state.get('material') or ''} {state.get('weight') or ''}".strip()
    want = f"{prompt} ({feedback})" if prompt and feedback else (prompt or fallback_want)
    round_no = int(state.get("round") or 1)

    # Refresh technical gate via `sfx_quality.check` only if missing from a variant.
    for v in raw_variants:
        ctx.check_cancelled()
        gate = v.get("gate")
        if not isinstance(gate, Mapping) or "pass" not in gate or "measures" not in gate:
            path = Path(str(v.get("audioPath") or ""))
            if not path.is_file():
                path = sfx_engine.audio_path(ctx.store, str(v["id"]))
                v["audioPath"] = str(path)
            x, sr = sfx_master.read_wav(path)
            v_class = str(v.get("soundClass") or sound_class)
            checked = sfx_quality.check(x, sr, v_class)
            v["gate"] = sfx_engine._gate_summary(checked)

    # Call `sfx_judge` across variants only when configured and not already scored during `synthesize`.
    already_scored = any(_valid_judge_score(v.get("judge")) is not None for v in raw_variants)
    already_checked = all(bool(v.get("judgeChecked")) for v in raw_variants)
    judge_error: str | None = None
    if not already_scored and not already_checked:
        judged, judge_error = _run_judge_once(ctx, raw_variants, want, round_no)
        for v, score in zip(raw_variants, judged):
            v["judge"] = score
            v["judgeChecked"] = True
            if judge_error:
                warnings = list(v.get("warnings") or [])
                warnings.append(f"judge_error:{judge_error}")
                v["warnings"] = warnings
        if judge_error:
            ctx.log(f"audition: listening judge error ({judge_error}); continuing unjudged")

    scored_variants: list[SfxVariant] = []
    for v in raw_variants:
        scores = _build_scores(v.get("gate"), v.get("judge"))
        scored_variants.append({**v, "scores": scores})  # type: ignore[misc]

    recommended = _best_variant(scored_variants)
    assert recommended is not None
    candidates_for_best = [recommended]
    prev_best = state.get("bestVariant")
    if isinstance(prev_best, Mapping) and prev_best.get("id"):
        candidates_for_best.append(dict(prev_best))
    best_overall = _best_variant(candidates_for_best) or recommended

    report = {
        "round": round_no,
        "recommendedId": recommended["id"],
        "bestOverallId": best_overall["id"],
        "variants": [{"id": v["id"], "name": v.get("name"), "scores": v["scores"]} for v in scored_variants],
    }
    out_dir = ctx.new_dir()
    (out_dir / "audition_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    passed_count = sum(1 for v in scored_variants if v["scores"]["meetsBar"])
    ctx.log(
        f"audition: round={round_no} passed={passed_count}/{len(scored_variants)} "
        f"recommended={recommended['id']} meetsBar={recommended['scores']['meetsBar']}"
    )
    return {
        "variants": scored_variants,
        "recommendedId": str(recommended["id"]),
        "bestVariant": dict(best_overall),  # type: ignore[typeddict-item]
        "history": [
            {
                "node": "audition",
                "round": round_no,
                "recommendedId": str(recommended["id"]),
                "meetsBar": bool(recommended["scores"]["meetsBar"]),
                "passedCount": passed_count,
            }
        ],
    }


def _audit_line_zh(variant: Mapping[str, Any]) -> str:
    scores = variant.get("scores") if isinstance(variant.get("scores"), Mapping) else {}
    measures = scores.get("measures") if isinstance(scores.get("measures"), Mapping) else {}
    parts: list[str] = []
    if scores.get("usable") is not None:
        parts.append(tr("听感 {score}/10", score=scores["usable"]))
    is_loop = sfx_classes.is_loop(str(variant.get("soundClass") or ""))
    lufs = measures.get("lufsI") if is_loop else measures.get("lufsMMax")
    if lufs is not None:
        parts.append(tr("响度 {lufs} LUFS", lufs=lufs))
    if measures.get("truePeakDb") is not None:
        parts.append(tr("真峰值 {tp} dBTP", tp=measures["truePeakDb"]))
    if not scores.get("meetsBar"):
        parts.append(_failure_detail_zh(variant))
    return " · ".join(parts) if parts else tr("通过质量检查")


def review_audition(state: State) -> InterruptRequest:
    variants = list(state.get("variants") or [])
    recommended_id = state.get("recommendedId")
    if not recommended_id and variants:
        best = _best_variant(variants)
        recommended_id = str(best["id"]) if best else None
    sound_class = str(state.get("soundClass") or "")
    class_label = sfx_classes.label(sound_class) if sound_class in sfx_classes.SOUND_CLASSES else tr("音效")
    passed_count = sum(1 for v in variants if _variant_meets_bar(v))

    items = []
    for idx, v in enumerate(variants):
        vid = str(v["id"])
        raw_scores = v.get("scores")
        scores = raw_scores if isinstance(raw_scores, Mapping) else _build_scores(v.get("gate"), v.get("judge"))
        item_warnings = [str(w) for w in (v.get("warnings") or [])]
        if not scores.get("meetsBar"):
            item_warnings.insert(0, _failure_detail_zh(v))
        items.append({
            "id": vid,
            "label": str(v.get("name") or tr("变体 #{n}", n=idx + 1)),
            "status": "pending" if scores.get("meetsBar") else "warning",
            "meta": {
                "audioPath": str(v.get("audioPath") or ""),
                "audioUrl": str(v.get("audioUrl") or ""),
                "scores": dict(scores),
                "durationSec": v.get("durationSec"),
                "sampleRate": v.get("sampleRate"),
                "engine": v.get("engine"),
                "seed": v.get("seed"),
                "recommended": vid == recommended_id,
                "warnings": item_warnings,
                "audit": _audit_line_zh(v),
            },
            "editableFields": {"pick": vid == recommended_id},
        })

    return {
        "kind": "audio_review",
        "title": tr("试听并挑选音效变体"),
        "summary": tr(
            "{cls}：共 {total} 个变体，{ok} 个达到质量标准",
            cls=class_label,
            total=len(items),
            ok=passed_count,
        ),
        "items": items,
        "assetId": str(recommended_id) if recommended_id else None,
        "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("选用变体并母带导出"), "style": "primary"},
            {"action": "revise", "label": tr("按意见重新合成"), "style": "secondary", "requiresNote": False},
            {"action": "abort", "label": tr("放弃"), "style": "danger"},
        ],
        "data": {
            "soundClass": sound_class,
            "material": state.get("material") or "",
            "weight": state.get("weight") or "",
            "params": state.get("params") or {},
            "recommendedId": recommended_id,
            "reworkCount": int(state.get("reworkCount") or 0),
            "round": int(state.get("round") or 1),
            "format": state.get("format") or "wav",
        },
    }


def judge_audition(state: State) -> ResumeDecision:
    """Pure unattended judge (no context, no IO): pick the best variant reaching the bar, else request revise."""
    variants = list(state.get("variants") or [])
    best = _best_variant(variants)
    if best is None:
        return {"action": "revise", "note": "no synthesized variants"}
    if _variant_meets_bar(best):
        vid = str(best["id"])
        return {
            "action": "approve",
            "itemDecisions": {vid: {"pick": True, "accept": True}},
        }
    return {"action": "revise", "note": _failure_note(best)}


def apply_audition(state: State, decision: ResumeDecision) -> dict[str, Any]:
    ctx: Any = gates.context()
    variants = [dict(v) for v in (state.get("variants") or [])]
    round_no = int(state.get("round") or 1)
    rework_count = int(state.get("reworkCount") or 0)
    max_rework = int(ctx.policy().get("maxRework", DEFAULT_MAX_REWORK))
    raw_action = decision.get("action")
    action = "approve" if raw_action is None or str(raw_action).strip() == "" else str(raw_action).strip()
    if action not in ("approve", "revise", "replan"):
        raise Problem(422, tr("无效的审核操作：{action}", action=action), code="WORKFLOW_BAD_INPUT")

    if action in ("revise", "replan"):
        note = _collect_revise_note(decision)
        tweaks = _apply_form_tweaks(state, decision.get("formValues"))
        if rework_count < max_rework:
            update: dict[str, Any] = {
                **tweaks,
                "reworkCount": rework_count + 1,
                "feedback": note or state.get("feedback") or "",
                "history": [
                    {
                        "node": "audition",
                        "decision": "revise",
                        "round": round_no,
                        "reworkCount": rework_count + 1,
                        "note": note,
                    }
                ],
            }
            if tweaks:
                merged = {**state, **tweaks}
                cid, mat, wt = _resolve_class_spec(merged)
                update["plan"] = _build_plan(
                    cid,
                    mat,
                    wt,
                    sfx_layering.clamp_params(merged.get("params")),
                    int(merged.get("variations") or DEFAULT_VARIATIONS),
                    str(merged.get("format") or "wav"),
                )
            return update

        # Rework cap reached: deliver the best variant seen across all rounds with passed=False and a doubt.
        pool = list(variants)
        prev_best = state.get("bestVariant")
        if isinstance(prev_best, Mapping) and prev_best.get("id"):
            pool.append(dict(prev_best))
        fallback = _best_variant(pool)
        if fallback is None:
            raise Problem(422, tr("没有可供选用的音效变体"), code="WORKFLOW_NO_VARIANTS")
        detail = (
            _failure_detail_zh(fallback)
            if not _variant_meets_bar(fallback)
            else (note or tr("多次重合成仍未满足修改要求"))
        )
        ctx.doubt({
            "componentId": str(fallback["id"]),
            "anchor": None,
            "what": tr(
                "已达到最大返工次数（{max_rework} 次），按当前最佳变体继续导出：{detail}",
                max_rework=max_rework,
                detail=detail,
            ),
            "tried": rework_count,
            "tool": "",
            "nodeId": "audition",
        })
        return {
            "pickedId": str(fallback["id"]),
            "pickedVariant": fallback,
            "passed": False,
            "history": [
                {
                    "node": "audition",
                    "decision": "cap_reached",
                    "round": round_no,
                    "reworkCount": rework_count,
                    "pickedId": str(fallback["id"]),
                    "passed": False,
                }
            ],
        }

    picked = _resolve_picked_variant(variants, decision, state.get("recommendedId"))
    meets_bar = _variant_meets_bar(picked)
    if not meets_bar:
        ctx.doubt({
            "componentId": str(picked["id"]),
            "anchor": None,
            "what": tr("选用的音效变体未达到质量标准（{detail}），请复核", detail=_failure_detail_zh(picked)),
            "tried": rework_count,
            "tool": "",
            "nodeId": "audition",
        })
    return {
        "pickedId": str(picked["id"]),
        "pickedVariant": picked,
        "passed": bool(meets_bar),
        "history": [
            {
                "node": "audition",
                "decision": "approve",
                "round": round_no,
                "pickedId": str(picked["id"]),
                "passed": bool(meets_bar),
            }
        ],
    }


def route_audition(state: State) -> str | None:
    """Pure router reading the latest audition decision from `state["history"]`."""
    for entry in reversed(state.get("history") or []):
        if entry.get("node") == "audition" and "decision" in entry:
            return "synthesize" if entry["decision"] == "revise" else None
    return None


# ---------------------------------------------------------------------------
# Node 4: master — loudness & true-peak mastering of the picked variant
# ---------------------------------------------------------------------------


def master(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    ctx.check_cancelled()

    picked_id = state.get("pickedId") or state.get("recommendedId")
    if not picked_id:
        best = _best_variant(list(state.get("variants") or []))
        picked_id = str(best["id"]) if best else None
    if not picked_id:
        raise Problem(422, tr("没有选定可进行母带处理的音效"), code="WORKFLOW_NO_VARIANTS")

    picked_variant = state.get("pickedVariant") or {}
    sound_class = str(state.get("soundClass") or picked_variant.get("soundClass") or "") or None

    ctx.tool("sfx_master", f"{picked_id} ({sound_class or 'auto'})")
    res = sfx_engine.master_audio(ctx.store, str(picked_id), sound_class)
    ctx.check_cancelled()

    rec = res["audio"]
    mastering = res["mastering"]
    gate = res["gate"]
    master_id = str(rec["id"])

    out_dir = ctx.new_dir()
    src_wav = sfx_engine.audio_path(ctx.store, master_id)
    dst_wav = out_dir / f"mastered_{master_id}.wav"
    shutil.copyfile(src_wav, dst_wav)

    gate_pass = bool(gate.get("pass"))
    if not gate_pass:
        codes = [_failure_label(str(f.get("code"))) for f in (gate.get("failures") or [])]
        ctx.doubt({
            "componentId": master_id,
            "anchor": None,
            "what": tr("母带标准化后的音效未通过技术质量检查（{codes}）", codes="、".join(codes) or tr("技术检查失败")),
            "tried": int(state.get("reworkCount") or 0),
            "tool": "",
            "nodeId": "master",
        })

    overall_passed = False if state.get("passed") is False else gate_pass
    mastered_info = {
        "audioId": master_id,
        "sourceAudioId": str(picked_id),
        "name": str(rec.get("name") or ""),
        "soundClass": str(rec.get("soundClass") or sound_class or ""),
        "durationSec": float(rec.get("durationSec") or 0.0),
        "sampleRate": int(rec.get("sampleRate") or sfx_engine.SAMPLE_RATE),
        "audioPath": str(dst_wav),
        "audioUrl": str(rec.get("fileRoute") or f"/production/sfx/file/{master_id}"),
        "mastering": mastering,
        "gate": gate,
    }
    ctx.log(
        f"master: source={picked_id} -> mastered={master_id} gainDb={mastering.get('gainDb')} "
        f"limiterDb={mastering.get('limiterDb')} gatePass={gate_pass}"
    )
    return {
        "mastered": mastered_info,
        "passed": overall_passed,
        "history": [
            {
                "node": "master",
                "audioId": master_id,
                "sourceAudioId": str(picked_id),
                "gatePass": gate_pass,
            }
        ],
    }


def review_master(state: State) -> InterruptRequest:
    mastered = state.get("mastered") or {}
    gate = mastered.get("gate") or {}
    mastering = mastered.get("mastering") or {}
    scores = _build_scores(gate, None)
    aid = str(mastered.get("audioId") or "")
    item = {
        "id": aid or "mastered",
        "label": str(mastered.get("name") or tr("母带成品")),
        "status": "pending" if scores["gatePass"] else "warning",
        "meta": {
            "audioPath": str(mastered.get("audioPath") or ""),
            "audioUrl": str(mastered.get("audioUrl") or ""),
            "scores": scores,
            "mastering": mastering,
            "durationSec": mastered.get("durationSec"),
            "sampleRate": mastered.get("sampleRate"),
            "audit": tr(
                "增益 {gain} dB · 限幅 {lim} dB · 真峰值 {tp} dBTP",
                gain=mastering.get("gainDb", 0),
                lim=mastering.get("limiterDb", 0),
                tp=(mastering.get("after") or {}).get("truePeakDb", "-"),
            ),
        },
    }
    return {
        "kind": "audio_review",
        "title": tr("确认母带标准化结果"),
        "summary": tr("已完成 48 kHz 响度与真峰值母带处理，确认后导出音效包"),
        "items": [item],
        "assetId": aid or None,
        "expiresAt": None,
        "options": [
            {"action": "approve", "label": tr("确认并导出"), "style": "primary"},
            {"action": "abort", "label": tr("放弃"), "style": "danger"},
        ],
        "data": {"mastered": mastered},
    }


def judge_master(state: State) -> ResumeDecision:
    return {"action": "approve"}


# ---------------------------------------------------------------------------
# Node 5: export — package WAV / OGG set and single deliverable audio file
# ---------------------------------------------------------------------------


def export(state: State) -> dict[str, Any]:
    ctx: Any = gates.context()
    ctx.check_cancelled()

    mastered = state.get("mastered") or {}
    master_id = str(mastered.get("audioId") or state.get("pickedId") or "")
    if not master_id:
        raise Problem(422, tr("缺少可导出的母带音效"), code="WORKFLOW_NO_VARIANTS")

    fmt = str(state.get("format") or "wav").strip().lower()
    if fmt not in EXPORT_FORMATS:
        raise Problem(422, tr("导出格式只能是 wav 或 ogg"), code="WORKFLOW_BAD_INPUT")

    base_name = str(state.get("name") or mastered.get("name") or state.get("soundClass") or "sfx").strip()[:64] or "sfx"
    export_ids: list[str] = [master_id]
    if state.get("exportAll"):
        picked_source = str(mastered.get("sourceAudioId") or state.get("pickedId") or "")
        for v in state.get("variants") or []:
            vid = str(v.get("id") or "")
            if vid and vid not in export_ids and vid != picked_source:
                export_ids.append(vid)
        export_ids = export_ids[:16]

    ctx.tool("sfx_export_set", f"{len(export_ids)} clip(s) as {fmt}")
    zip_bytes = sfx_engine.export_set(ctx.store, export_ids, base_name, fmt)
    audio_bytes, media_type, ext = sfx_engine.export_audio(ctx.store, master_id, fmt)
    ctx.check_cancelled()

    out_dir = ctx.new_dir()
    stem = _safe_stem(base_name)
    zip_path = out_dir / f"{stem}_{fmt}_set.zip"
    file_path = out_dir / f"{stem}.{ext}"
    zip_path.write_bytes(zip_bytes)
    file_path.write_bytes(audio_bytes)
    rr_names = sfx_master.round_robin_names(base_name, len(export_ids))

    exported_info = {
        "assetId": master_id,
        "ids": export_ids,
        "format": ext,
        "mediaType": media_type,
        "zipPath": str(zip_path),
        "filePath": str(file_path),
        "sizeBytes": len(zip_bytes),
        "fileSizeBytes": len(audio_bytes),
        "roundRobin": rr_names,
    }
    ctx.log(f"export: assetId={master_id} format={ext} zip={zip_path.name} ({len(zip_bytes)} bytes)")
    return {
        "exported": exported_info,
        "history": [
            {
                "node": "export",
                "assetId": master_id,
                "format": ext,
                "zipPath": str(zip_path),
                "filePath": str(file_path),
            }
        ],
    }


def review_export(state: State) -> InterruptRequest:
    exported = state.get("exported") or {}
    return {
        "kind": "form_confirm",
        "title": tr("音效包已导出"),
        "summary": tr(
            "已导出 {fmt} 格式（共 {n} 个文件）",
            fmt=str(exported.get("format") or "wav").upper(),
            n=len(exported.get("ids") or []),
        ),
        "items": [],
        "assetId": exported.get("assetId"),
        "expiresAt": None,
        "options": [{"action": "approve", "label": tr("完成"), "style": "primary"}],
        "data": {"exported": exported},
    }


def judge_export(state: State) -> ResumeDecision:
    return {"action": "approve"}
