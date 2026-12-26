"""The scene director: an agent works in the scene that is open, or a scene is checked frame by frame and handed over as a
package for an engine (compose, sample, review, export)."""

from __future__ import annotations

from functools import partial
from types import ModuleType
from typing import Any, Callable

from ... import scene_compose, scenes
from ...i18n import tr
from ...scene_design import engines, schema
from ...sound_design import library as sounds
from ...store import Problem
from .. import registry, stages, workshop_steps
from ..scene_steps import steps
from ..scene_steps.steps import SceneState
from ..types import GraphSpec, NodeSpec, State, WorkflowDefinition

KEY_STOPS = frozenset({"check", "review"})
EVERY_STOPS = frozenset({"check", "compose", "review", "export"})
# What is selected in the scene and where the playhead stands. It says what the words are about, nothing is limited to it.
CONTEXT = frozenset({"frame", "selectedActorId", "selectedItemId", "selectedAudioId", "selectedShotId", "selectedCueId", "selectedName"})


class SceneRunState(workshop_steps.WorkshopState, SceneState, total=False):
    """The agent's work in the open scene, or a scene on its way to an engine."""


_COMPOSE_LIST_KEYS = ("actors", "assetIds", "items", "vfxIds", "audioClips", "audioIds")
_COMPOSE_SINGLE_KEYS = ("assetId", "audioId")
# What only a new scene takes: a saved one or one given whole has its own.
_NEW_ONLY = (*_COMPOSE_LIST_KEYS, *_COMPOSE_SINGLE_KEYS, *scene_compose.GIVEN)
_INPUT_FIELDS = frozenset({
    *_NEW_ONLY, "name", "description", "target", "sceneId", "scene", "sampleFrames", "leaveOut",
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
        when=("deliver",),
        fn=fn or getattr(module, node_id),
        review=getattr(module, f"review_{node_id}", None),
        judge=getattr(module, f"judge_{node_id}", None),
        apply=getattr(module, f"apply_{node_id}", None),
        route=route or getattr(module, f"route_{node_id}", None),
        reads=reads,
        writes=writes,
    )


MAIN_NODES = (
    NodeSpec(id="look", label=tr("查看现场"), stage="make", fn=workshop_steps.look, next="make", when=("new",),
             saves=tr("开工前场景里已有的问题"), redo=tr("这一步"), writes=("before",)),
    *workshop_steps.nodes("scene", when=("new",)),
    _node(
        steps,
        "compose",
        tr("资产摆放与对帧编排"),
        "make",
        next="sample",
        saves=tr("编排后的场景数据与存档编号"),
        redo=tr("重新编排并保存场景"),
        writes=("scene", "sceneId"),
    ),
    _node(
        steps,
        "sample",
        tr("关键帧抽检渲染"),
        "look",
        next="review",
        saves=tr("关键帧渲染图与抽检结果"),
        redo=tr("重新采样并渲染关键帧"),
        reads=("scene", "sceneId"), writes=("scene", "frames"),
    ),
    _node(
        steps,
        "review",
        tr("抽帧批注修改"),
        "look",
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
        "look",
        next="sample",
        hidden=True,
        reads=("scene", "sceneId"),
    ),
    _node(
        steps,
        "export",
        tr("导出场景包"),
        "deliver",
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


def _as_request(raw: dict[str, Any]) -> dict[str, Any]:
    """The input of an earlier run as a request again."""
    given = {**raw, **raw.get("composeParams", {})}
    return {key: value for key, value in given.items() if key not in ("sourceMode", "composeParams") and value not in (None, [])}


def _check_named(store: Any, data: dict[str, Any]) -> None:
    """The models and sounds a new scene is made of are in the library."""
    for rows, ids, ref, find in (("actors", "assetIds", "assetId", store.asset), ("audioClips", "audioIds", "audioId", partial(sounds.get, store))):
        for ident in [*(row.get(ref) for row in data.get(rows) or () if isinstance(row, dict)), *(data.get(ids) or ()), data.get(ref)]:
            if isinstance(ident, str) and ident.strip():  # the step says what is wrong with any other
                try:
                    find(ident.strip())
                except Problem as exc:
                    raise _fail(str(exc)) from exc


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the input of `POST /workflow/runs` for the `scene` domain."""
    if raw.get("deliver") is None:
        data = workshop_steps.taken("scene", store, raw, CONTEXT)
        if not (data["prompt"] or data["attachments"]):
            raise _fail(tr("请输入指令描述"))
        return data
    if more := set(raw) - {"deliver"}:
        raise _fail(tr("检查并导出场景时只写 deliver，不能同时有：{names}", names=", ".join(sorted(more))))
    return {"deliver": _handover(store, raw["deliver"])}


def _handover(store: Any, raw: Any) -> dict[str, Any]:
    """The scene to check and export: one that is saved, one given whole, or a new one made of things of the library."""
    if not isinstance(raw, dict):
        raise _fail(tr("场景工作流输入必须是对象"))
    if "sourceMode" in raw and isinstance(raw.get("composeParams", {}), dict):
        raw = _as_request(raw)
    data = dict(raw)
    try:
        scenes.check_fields(data, _INPUT_FIELDS, "deliver")
    except Problem as exc:
        raise _fail(str(exc)) from exc

    target = data.get("target")
    if target is None:
        raise _fail(tr("请选择要导出到哪个引擎：{names}。", names="、".join(engines.ENGINES)))
    engines.engine(target)

    raw_scene_id = data.get("sceneId")
    scene_id = str(raw_scene_id).strip() if isinstance(raw_scene_id, str) and raw_scene_id.strip() else None
    if raw_scene_id is not None and scene_id is None:
        raise _fail(tr("场景编号必须是非空字符串"))

    raw_scene = data.get("scene")
    if raw_scene is not None and not isinstance(raw_scene, dict):
        raise _fail(tr("场景数据必须为对象"))
    name = str(data.get("name") or "").strip()
    if raw_scene is not None:
        raw_scene = {**raw_scene, **({"name": name} if name else {})}
        try:
            scenes.check_scene(raw_scene)
        except Problem as exc:
            raise _fail(str(exc)) from exc
    if raw_scene is not None and scene_id is not None:
        raise _fail(tr("请给出要导出的场景：scene（场景内容）或 sceneId（已保存场景的 ID），二选一。"))
    if raw_scene is not None or scene_id is not None:
        given = [key for key in _NEW_ONLY if data.get(key) is not None]
        if given:
            raise _fail(tr("已经给出了场景，不能再给 {fields}。", fields=", ".join(given)))

    for key in _COMPOSE_LIST_KEYS:
        if key in data and data[key] is not None and not isinstance(data[key], list):
            raise _fail(tr("{key} 必须是数组", key=key))

    has_compose = any(bool(data.get(k)) for k in (*_COMPOSE_LIST_KEYS, *_COMPOSE_SINGLE_KEYS, "ui", "set"))

    saved_existing: dict[str, Any] | None = None
    if raw_scene is None and scene_id is not None:
        try:
            saved_existing = scenes.get_scene(store, scene_id)
        except Problem as exc:
            raise _fail(tr("找不到指定的已保存场景：{id}", id=scene_id)) from exc

    known = raw_scene if raw_scene is not None else (saved_existing or {}).get("scene")
    frames = known["frames"] if known else _positive_int(data["frames"] if data.get("frames") is not None else schema.blank()["frames"], "frames", 1, schema.LONGEST)

    sample_frames: list[int] = []
    if data.get("sampleFrames") is not None:
        raw_frames = data["sampleFrames"]
        if not isinstance(raw_frames, list) or not raw_frames:
            raise _fail(tr("抽检帧列表必须是非空整数数组"))
        for value in raw_frames:
            sample_frames.append(_positive_int(value, "sampleFrames", 0, frames - 1))
        sample_frames = sorted(set(sample_frames))

    description = str(data.get("description") or "").strip()
    leave_out = engines.leave_out(data.get("leaveOut"))
    # The error names what the package goes without like that of an export: the app asks about it. Of a new scene only the
    # effects can be told now; the export asks a person about the rest.
    effects = [{"id": row.get("id"), "visible": row.get("visible", True), "name": str(row.get("name") or row.get("prompt") or row.get("assetId"))} for row in data.get("items") or () if isinstance(row, dict)]
    effects += [{"id": ident, "visible": True, "name": str(ident)} for ident in data.get("vfxIds") or ()]
    engines.check_complete(store, known or {"actors": [], "items": effects, "ui": []}, target, leave_out)
    base = {"description": description, "target": target, "sampleFrames": sample_frames, "leaveOut": leave_out}
    if raw_scene is not None:
        if schema.bare(raw_scene):
            raise _fail(tr("场景里什么都没有，请至少给出一个模型、特效、音频、界面或布景。"))
        return {**base, "sourceMode": "raw", "name": raw_scene["name"], "sceneId": None, "scene": scenes._protect_scene_for_storage(raw_scene)}

    if saved_existing is not None:
        return {**base, "sourceMode": "existing", "name": name or saved_existing["name"], "sceneId": scene_id,
                "description": description or saved_existing["description"]}

    if data.get("fps") is not None:
        _positive_int(data["fps"], "fps", schema.FORMAT["fps"]["min"], schema.FORMAT["fps"]["max"])
    if not has_compose:
        raise _fail(tr("请给出已有场景的编号、完整的场景数据，或至少一个模型、特效、音频、界面或布景"))
    _check_named(store, data)

    compose_params = scenes._protect_scene_for_storage(
        {key: data[key] for key in (*_COMPOSE_LIST_KEYS, *scene_compose.GIVEN) if data.get(key) is not None})
    if description:
        compose_params["description"] = description
    return {
        **base,
        "sourceMode": "compose",
        "name": name or tr("新建场景"),
        "sceneId": None,
        "composeParams": compose_params,
        "assetId": str(data["assetId"]).strip() if data.get("assetId") else None,
        "audioId": str(data["audioId"]).strip() if data.get("audioId") else None,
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
    if not state.get("deliver"):
        return workshop_steps.digest("scene", state)
    bundle = state.get("bundle") or {}
    counts = bundle.get("counts") or state.get("counts") or {"models": 0, "vfx": 0, "audio": 0}
    target = bundle.get("target") or state["deliver"]["target"]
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
        **{key: bundle.get(key) for key in ("path", "open", "manifestPath", "notes")},
        "target": target,
        "counts": counts,
        "passed": passed,
        "summary": summary,
        **({} if passed else {"reasons": unmet_reasons(state)}),
    }


# ---------------------------------------------------------------- definition


registry.register(WorkflowDefinition(
    id="scene.standard", domain="scene", delivers=lambda given: given.get("deliver") is not None,
    version=3, input_since=3,  # it only checked and exported a scene before, on another input
    label=tr("制作场景"), summary=tr("在打开的场景里安排角色、特效、声音和镜头，并检查能否导出；也能抽几帧审阅场景，确认后导出引擎包"),
    graphs={"main": GraphSpec(name="main", state=SceneRunState, entry="look", nodes=MAIN_NODES, enters=("compose",),
                              enter=lambda state: "compose" if state.get("deliver") else None)},
    stages=(stages.MAKE, stages.LOOK, stages.DELIVER), key_stops=KEY_STOPS, every_stops=EVERY_STOPS,
    # The scene exists only in the open app window.
    needs=(("agentCli",), ("appWindow",)), prepare=prepare, digest=digest))
