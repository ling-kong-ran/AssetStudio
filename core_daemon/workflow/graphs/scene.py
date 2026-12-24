"""The Scene Director workshop as a workflow: compose -> sample -> review (key stop) -> export."""

from __future__ import annotations

from types import ModuleType
from typing import Any, Callable

from ... import scene_director, scenes
from ...i18n import tr
from ...store import Problem
from .. import registry
from ..scene_steps import steps
from ..scene_steps.steps import SceneState, VALID_TARGETS
from ..types import GraphSpec, NodeSpec, StageSpec, State, WorkflowDefinition

DOMAIN = "scene"

STAGES = (
    StageSpec("compose", tr("编排场景")),
    StageSpec("sample", tr("关键帧抽检")),
    StageSpec("review", tr("抽帧审阅")),
    StageSpec("export", tr("导出场景包")),
)
KEY_STOPS = frozenset({"review"})
EVERY_STOPS = frozenset({"compose", "review", "export"})

_COMPOSE_LIST_KEYS = ("actors", "assetIds", "items", "vfxIds", "audioClips", "audioIds")
_COMPOSE_SINGLE_KEYS = ("assetId", "audioId")
# `prompt` and `imageBase64` come with every start request of the app (src/workflow/start.ts); this workflow has no use
# for them.
_INPUT_FIELDS = frozenset({
    *_COMPOSE_LIST_KEYS, *_COMPOSE_SINGLE_KEYS, "name", "description", "target", "sceneId", "scene", "fps",
    "durationFrames", "environment", "camera", "sampleFrames", "expectedCredits", "leaveOut", "prompt", "imageBase64",
})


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
        by=by,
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
        reads=reads,
        writes=writes,
    )


MAIN_NODES = (
    _node(
        steps,
        "compose",
        tr("资产摆放与对帧编排"),
        "compose",
        next="sample",
        saves=tr("编排后的场景数据与存档编号"),
        redo=tr("重新编排并保存场景"),
        writes=("scene", "sceneId"),
    ),
    _node(
        steps,
        "sample",
        tr("关键帧抽检渲染"),
        "sample",
        next="review",
        saves=tr("关键帧渲染图与抽检结果"),
        redo=tr("重新采样并渲染关键帧"),
        reads=("scene", "sceneId"), writes=("scene", "frames"),
    ),
    _node(
        steps,
        "review",
        tr("抽帧批注修改"),
        "review",
        next="export",
        routes=("edit_frames",),
        saves=tr("抽帧审阅结论与批注记录"),
        redo=tr("重新审阅关键帧"),
        reads=("frames",), writes=("passed",),
    ),
    _node(
        steps,
        "edit_frames",
        tr("应用抽帧修改"),
        "review",
        next="sample",
        hidden=True,
        reads=("scene", "sceneId"),
    ),
    _node(
        steps,
        "export",
        tr("导出场景包"),
        "export",
        next=None,
        saves=tr("引擎场景包与时间线清单"),
        redo=tr("重新导出场景包"),
        reads=("scene", "sceneId"), writes=("bundle",),
    ),
)


# ---------------------------------------------------------------- input and digest


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def _positive_int(raw: Any, field: str, low: int, high: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not (low <= raw <= high):
        raise _fail(tr("{field} 需要在 {low} 到 {high} 之间的整数。", field=field, low=low, high=high))
    return raw


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the input of `POST /workflow/runs` for the `scene` domain."""
    if not isinstance(raw, dict):
        raise _fail(tr("场景工作流输入必须是对象"))
    data = dict(raw)
    try:
        scenes.check_fields(data, _INPUT_FIELDS, "input")
    except Problem as exc:
        raise _fail(str(exc)) from exc

    target = str(data.get("target") or "unity").strip().lower()
    if target not in VALID_TARGETS:
        raise _fail(tr("不支持的导出引擎：{target}", target=target))

    raw_scene_id = data.get("sceneId")
    scene_id = str(raw_scene_id).strip() if isinstance(raw_scene_id, str) and raw_scene_id.strip() else None
    if raw_scene_id is not None and scene_id is None:
        raise _fail(tr("场景编号必须是非空字符串"))

    raw_scene = data.get("scene")
    if raw_scene is not None and not isinstance(raw_scene, dict):
        raise _fail(tr("场景数据必须为对象"))
    if raw_scene is not None:
        try:
            scenes.check_scene_fields(raw_scene)
            # The compose step numbers rows without an id. Whatever else the app needs to open the scene is asked for now.
            scenes.check_scene_rows({**raw_scene, **{
                key: [{"id": f"{key}_{index}", **row} if isinstance(row, dict) else row for index, row in enumerate(raw_scene[key])]
                for key in ("items", "actors", "audioClips") if isinstance(raw_scene.get(key), list)}})
        except Problem as exc:
            raise _fail(str(exc)) from exc

    for key in _COMPOSE_LIST_KEYS:
        if key in data and data[key] is not None and not isinstance(data[key], list):
            raise _fail(tr("{key} 必须是数组", key=key))

    has_compose = any(bool(data.get(k)) for k in (*_COMPOSE_LIST_KEYS, *_COMPOSE_SINGLE_KEYS))

    saved_existing: dict[str, Any] | None = None
    if raw_scene is None and scene_id is not None and not has_compose:
        try:
            saved_existing = scenes.get_scene(store, scene_id)
        except Problem as exc:
            raise _fail(tr("找不到指定的已保存场景：{id}", id=scene_id)) from exc

    base_scene = raw_scene if raw_scene is not None else ((saved_existing or {}).get("scene") or {})
    # An error that names what the package goes without is the same as that of an export: the app asks about it.
    leave_out = scene_director.leave_out(data.get("leaveOut"))
    scene_director.check_complete(base_scene or {"items": [*(data.get("items") or []), *({"name": ident} for ident in data.get("vfxIds") or [])]},
                                  target, leave_out)
    duration = _positive_int(
        data.get("durationFrames", base_scene.get("durationFrames", 180)),
        "durationFrames",
        1,
        1_000_000,
    )
    fps = _positive_int(data.get("fps", base_scene.get("fps", 30)), "fps", 1, 240)

    sample_frames: list[int] = []
    if data.get("sampleFrames") is not None:
        raw_frames = data["sampleFrames"]
        if not isinstance(raw_frames, list) or not raw_frames:
            raise _fail(tr("抽检帧列表必须是非空整数数组"))
        for value in raw_frames:
            sample_frames.append(_positive_int(value, "sampleFrames", 0, duration - 1))
        sample_frames = sorted(set(sample_frames))

    expected_credits: int | None = None
    if data.get("expectedCredits") is not None:
        expected_credits = _positive_int(data["expectedCredits"], "expectedCredits", 0, 1_000_000)

    name = str(data.get("name") or "").strip()[:80]
    description = str(data.get("description") or "").strip()[:300]
    def _validate_env(raw_env: Any) -> str:
        try:
            return scene_director._environment({"environment": raw_env})
        except Problem as exc:
            raise _fail(str(exc)) from exc

    if raw_scene is not None:
        scene_items = raw_scene.get("items") if isinstance(raw_scene.get("items"), list) else []
        scene_actors = raw_scene.get("actors") if isinstance(raw_scene.get("actors"), list) else []
        scene_audio = raw_scene.get("audioClips") if isinstance(raw_scene.get("audioClips"), list) else []
        if not scene_actors and not scene_items and not scene_audio:
            raise _fail(tr("场景数据至少需要包含一个模型、特效或音频"))
        resolved_name = name or str(raw_scene.get("name") or "").strip()[:80] or tr("新建场景")
        resolved_env = _validate_env(data.get("environment") if data.get("environment") is not None else raw_scene.get("environment"))
        return {
            "sourceMode": "raw",
            "name": resolved_name,
            "description": description,
            "target": target,
            "sceneId": scene_id,
            "scene": scenes._protect_scene_for_storage(raw_scene),
            "fps": fps,
            "durationFrames": duration,
            "environment": resolved_env,
            "sampleFrames": sample_frames,
            "expectedCredits": expected_credits,
            "leaveOut": leave_out,
        }

    if saved_existing is not None:
        resolved_name = name or saved_existing["name"]
        resolved_env = _validate_env(data.get("environment") if data.get("environment") is not None else base_scene.get("environment"))
        return {
            "sourceMode": "existing",
            "name": resolved_name,
            "description": description or str(saved_existing.get("description") or ""),
            "target": target,
            "sceneId": scene_id,
            "fps": fps,
            "durationFrames": duration,
            "environment": resolved_env,
            "sampleFrames": sample_frames,
            "expectedCredits": expected_credits,
            "leaveOut": leave_out,
        }

    if not has_compose:
        raise _fail(tr("请提供已有场景编号、场景数据，或至少一个模型、特效或音频"))

    resolved_name = name or tr("新建场景")
    resolved_env = _validate_env(data.get("environment"))
    compose_params = {
        key: data[key]
        for key in (
            "actors", "assetIds", "items", "vfxIds", "audioClips", "audioIds",
            "fps", "durationFrames", "camera", "environment", "description",
        )
        if key in data and data[key] is not None
    }
    compose_params = scenes._protect_scene_for_storage(compose_params)
    compose_params["fps"] = fps
    compose_params["durationFrames"] = duration
    compose_params["environment"] = resolved_env
    if description:
        compose_params["description"] = description

    return {
        "sourceMode": "compose",
        "name": resolved_name,
        "description": description,
        "target": target,
        "sceneId": None,
        "composeParams": compose_params,
        "assetId": str(data["assetId"]).strip() if data.get("assetId") else None,
        "audioId": str(data["audioId"]).strip() if data.get("audioId") else None,
        "fps": fps,
        "durationFrames": duration,
        "environment": str(compose_params["environment"]),
        "sampleFrames": sample_frames,
        "expectedCredits": expected_credits,
        "leaveOut": leave_out,
    }


def unmet_reasons(state: State) -> list[str]:
    reasons: list[str] = []
    checks = state.get("frameChecks") or {}
    for issue in checks.get("issues") or []:
        what = str(issue.get("what") or "").strip()
        if what:
            reasons.append(what)
    for entry in reversed(state.get("history") or []):
        if entry.get("node") == "review" and entry.get("decision") == "capped":
            reasons.append(
                tr("已达到最大返工次数（{n} 次）", n=int(entry.get("maxRework") or entry.get("reworkCount") or 0))
            )
            break
    return reasons or [tr("场景未通过抽帧审阅，详情见没把握清单")]


def digest(state: State) -> dict[str, Any]:
    bundle = state.get("bundle") or {}
    counts = bundle.get("counts") or state.get("counts") or {"models": 0, "vfx": 0, "audio": 0}
    target = str(bundle.get("target") or state.get("target") or "unity")
    name = str(state.get("name") or tr("新建场景"))
    passed = bool(state.get("passed", True))
    summary = tr(
        "{name}：已导出 {target} 场景包（{models} 模型 / {vfx} 特效 / {audio} 音频）",
        name=name,
        target=target,
        models=counts.get("models", 0),
        vfx=counts.get("vfx", 0),
        audio=counts.get("audio", 0),
    )
    if not passed:
        summary += tr("（未达标）")
    return {
        "assetId": state.get("sceneId"),
        "sceneId": state.get("sceneId"),
        "bundleDir": bundle.get("bundleDir"),
        "manifestPath": bundle.get("manifestPath"),
        "target": target,
        "counts": counts,
        "passed": passed,
        "summary": summary,
        **({} if passed else {"reasons": unmet_reasons(state)}),
    }


# ---------------------------------------------------------------- definition


DEFINITION = WorkflowDefinition(
    id="scene.standard",
    domain=DOMAIN,
    starts="action",
    default=True,
    label=tr("场景审阅与导出"),
    graphs={
        "main": GraphSpec(name="main", state=SceneState, entry="compose", nodes=MAIN_NODES),
    },
    stages=STAGES,
    key_stops=KEY_STOPS,
    every_stops=EVERY_STOPS,
    prepare=prepare,
    digest=digest,
)

registry.register(DEFINITION)
