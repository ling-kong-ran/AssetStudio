"""The motion workshop as a workflow: get the clip, retarget it onto the character, audit twelve frames from two
angles, let a person judge clipping and footwork, then pack the clips into the library."""

from __future__ import annotations

from typing import Any

from ... import blender, character_set, motion_tools, production
from ...i18n import tr
from ...references import workshop_pictures
from ...store import Problem, ProductionError
from .. import inputs, registry
from ..motion_steps import steps
from ..motion_steps.state import MotionState
from ..types import GraphSpec, NodeSpec, StageSpec, State, WorkflowDefinition

DOMAIN = "motion"
SOURCES = ("motion", "text", "preset", "video", "generated_video")
T2M_PROVIDERS = ("auto", "design", "local_neural", "cloud_api")
MOCAP_BACKENDS = ("auto", "mediapipe_3d_savgol", "gvhmr")
ROOT_MOTION_MODES = ("auto", "world", "in_place", "relative_hips")

STAGES = (StageSpec("rig", tr("绑骨与重定向")), StageSpec("audit", tr("姿态审计")), StageSpec("deliver", tr("入库")))
KEY_STOPS = frozenset({"audit"})
EVERY_STOPS = frozenset({"retarget", "audit", "pack"})


def _spec(node_id: str, label: str, stage: str, *, saves: str, redo: str, next: str | None = None,
          routes: tuple[str, ...] = (), reads: tuple[str, ...] = (), writes: tuple[str, ...] = ()) -> NodeSpec:
    return NodeSpec(
        id=node_id, label=label, stage=stage, fn=getattr(steps, node_id), saves=saves, redo=redo, next=next,
        routes=routes, review=getattr(steps, f"review_{node_id}", None), judge=getattr(steps, f"judge_{node_id}", None),
        apply=getattr(steps, f"apply_{node_id}", None), route=getattr(steps, f"route_{node_id}", None),
        validate_decision=getattr(steps, f"validate_{node_id}", None),
        reads=reads, writes=writes,
    )


NODES = (
    _spec("source", tr("获取动作"), "rig", next="clean", saves=tr("动作片段"), redo=tr("这一步"),
          writes=("motion",)),
    _spec("clean", tr("动捕清洗与锁足"), "rig", next="retarget", saves=tr("清洗后的动作与物理体检"),
          redo=tr("重新执行动捕清洗与锁足"),
          reads=("motion",), writes=("cleaned",)),
    _spec("retarget", tr("动作重定向"), "rig", next="audit", saves=tr("套在角色身上的动作"),
          redo=tr("按新的参数重新套一次"),
          reads=("motion", "cleaned"), writes=("rigged",)),
    _spec("audit", tr("12 帧多角度姿态审计"), "audit", next="pack", routes=("fix", "retarget"),
          saves=tr("12 帧正面和侧面的图、体检报告"), redo=tr("返工后重新审计"),
          reads=("rigged",), writes=("audit",)),
    _spec("fix", tr("修正动作与骨架"), "audit", next="retarget", saves=tr("修改后的动作、修复后的角色"),
          redo=tr("这一步"),
          reads=("motion", "audit")),
    _spec("pack", tr("多片段烘焙入库"), "deliver", next="export", saves=tr("多片段动作合集"), redo=tr("这一步"),
          reads=("motion", "rigged"), writes=("packed",)),
    _spec("export", tr("引擎包导出"), "deliver", saves=tr("FBX、GLB 或 BVH 动作包"), redo=tr("这一步"),
          reads=("motion", "rigged"), writes=("exported",)),
)


def _fail(text: str) -> Problem:
    return Problem(422, text, code="WORKFLOW_BAD_INPUT")


def _asset(store: Any, value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(tr("缺少{what}", what=what))
    try:
        store.check_asset_access(value.strip())
    except Problem as exc:
        if exc.code:
            raise
        raise _fail(tr("找不到{what}：{id}", what=what, id=value)) from exc
    return value.strip()


def _clean_retarget(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or set(raw) - set(steps.RETARGET_KEYS):
        raise _fail(tr("重定向参数无效"))
    return dict(raw)


def _clean_clips(store: Any, raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(c, dict) and (c.get("assetId") or c.get("presetId")) for c in raw):
        raise _fail(tr("每个动作片段需要给出 assetId 或 presetId"))
    for clip in raw:
        if clip.get("assetId"):
            _asset(store, clip["assetId"], tr("动作片段"))
    try:
        character_set.check_clips(raw)  # the packing step comes last, after the work that takes long
    except Problem as exc:
        raise _fail(str(exc)) from exc
    return [dict(c) for c in raw]


def _clean_export(store: Any, raw: Any) -> dict[str, Any] | None:
    from ... import motion_export

    if not raw:
        return None
    if not isinstance(raw, dict):
        raise _fail(tr("导出参数无效"))
    if str(raw.get("format", "fbx")).lower() not in motion_export.ALLOWED_EXPORT_FORMATS:
        raise _fail(tr("不支持的导出格式：{fmt}", fmt=str(raw.get("format"))))
    if str(raw.get("skeletonStandard", "source")).lower() not in motion_export.ALLOWED_SKELETON_STANDARDS:
        raise _fail(tr("不支持的骨骼命名标准：{standard}", standard=str(raw.get("skeletonStandard"))))
    if raw.get("rootMotionMode", "in_place") not in motion_export.ROOT_MOTION_MODES:
        raise _fail(tr("不支持的根运动模式：{mode}", mode=str(raw["rootMotionMode"])))
    if type(raw.get("fps", 30)) is not int:
        raise _fail(tr("导出参数无效"))
    if raw.get("modelId"):
        _asset(store, raw["modelId"], tr("目标角色资产"))
    return dict(raw)


def _can_be_looked_at(store: Any, data: dict[str, Any], kind: str) -> None:
    """What the audit needs, asked before the clip is made."""
    try:
        if data["mannequin"]:
            production.find_mannequin_glb(data["mannequin"])
        elif not data["modelId"]:
            if kind != "motion":  # every other source makes bones alone
                raise motion_tools.no_mannequin()
            with store.open_asset_path(data["motionId"]) as clip:
                if motion_tools.lacks_body(store.asset(data["motionId"]), clip):
                    raise motion_tools.no_mannequin(assetId=data["motionId"])
        blender.executable(store)
    except blender.BlenderError as exc:
        raise Problem(exc.status, exc.user_message, code=exc.code) from exc
    except ProductionError as exc:
        raise Problem(500, exc.user_message) from exc


def prepare(store: Any, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate the input of POST /workflow/runs and complete it."""
    data = dict(raw)
    given = [key for key in ("motionId", "prompt", "presetId", "videoPath", "videoPrompt") if str(data.get(key) or "").strip()]
    if len(given) != 1:
        raise _fail(tr("请只给出一种动作来源：已有动作、一句描述、内置预设或参考视频"))
    kind = {"motionId": "motion", "prompt": "text", "presetId": "preset", "videoPath": "video", "videoPrompt": "generated_video"}[given[0]]
    if kind == "motion":
        data["motionId"] = _asset(store, data["motionId"], tr("动作资产"))
    elif kind == "generated_video":
        seconds = data.get("seconds", 6)
        if type(seconds) is not int or seconds not in (4, 6, 8):
            raise _fail(tr("视频时长仅支持 4、6 或 8 秒"))
        data["seconds"] = seconds
        data["videoPrompt"] = str(data["videoPrompt"]).strip()
    elif kind == "text":
        data["prompt"] = str(data["prompt"]).strip()
    elif kind == "preset":
        data["presetId"] = str(data["presetId"]).strip()
    else:
        path = store.resolve(str(data["videoPath"])).expanduser()
        if not path.is_file():
            raise _fail(tr("找不到参考视频：{path}", path=str(data["videoPath"])))
        data["videoPath"] = str(path.resolve())
    sent = data.pop("attachments", None)
    # An earlier run that is started again has them already.
    pictures = inputs.kept_pictures(store, data["pictures"]) if data.get("pictures") else workshop_pictures(store, sent)
    if pictures and kind not in ("text", "generated_video"):
        raise _fail(tr("参考图和视频只在按文字描述做动作时用得上，这个动作来源不需要"))
    if kind == "generated_video" and any(row["seconds"] is not None for row in pictures):
        raise _fail(tr("已经有视频时，请用 videoPath 直接从它取动作，不必再生成一段视频"))
    data["pictures"] = pictures
    if data.get("modelId"):
        data["modelId"] = _asset(store, data["modelId"], tr("目标角色资产"))
    else:
        data["modelId"] = None
    raw_mannequin = data.get("mannequin")
    if raw_mannequin is not None and str(raw_mannequin).strip():
        mq = str(raw_mannequin).strip().lower()
        if mq not in ("female", "male"):
            raise _fail(tr("无效的人偶参数 {gender}，仅支持 female 或 male", gender=str(raw_mannequin)))
        data["mannequin"] = mq
    else:
        data["mannequin"] = None
    provider = str(data.get("provider") or "auto").strip().lower()
    if provider not in T2M_PROVIDERS:
        raise _fail(tr("不支持的动作生成通道：{provider}", provider=provider))
    data["provider"] = provider
    if pictures and kind == "text":
        from ... import motion_t2m

        try:
            motion_t2m.check_pictures(provider)
        except motion_t2m.T2MProviderError as exc:
            raise _fail(str(exc)) from exc
    mocap_backend = str(data.get("mocapBackend") or "auto").strip().lower()
    if mocap_backend not in MOCAP_BACKENDS:
        raise _fail(tr("不支持的视频动捕后端：{backend}", backend=mocap_backend))
    data["mocapBackend"] = mocap_backend
    root_mode = str(data.get("rootMotionMode") or "auto").strip().lower()
    if root_mode not in ROOT_MOTION_MODES:
        raise _fail(tr("不支持的根位移模式：{mode}", mode=root_mode))
    data["rootMotionMode"] = root_mode
    if kind in ("video", "generated_video"):
        from ... import motion_mocap

        try:
            motion_mocap.resolve_backend(mocap_backend, root_mode)
        except motion_mocap.MocapBackendError as exc:
            raise Problem(exc.status_code, str(exc), code="MOCAP_BACKEND") from exc
    if "clean" in data and data["clean"] is not None and not isinstance(data["clean"], (bool, dict)):
        raise _fail(tr("动捕清洗参数无效"))
    data["retarget"] = _clean_retarget(data.get("retarget"))
    data["clips"] = _clean_clips(store, data.get("clips"))
    data["export"] = _clean_export(store, data.get("export"))
    _can_be_looked_at(store, data, kind)
    data["source"] = kind
    data["name"] = str(data.get("name") or "").strip() or None
    return data


def digest(state: State) -> dict[str, Any]:
    packed = state.get("packed") or {}
    rigged = state.get("rigged") or {}
    asset_id = packed.get("assetId") or rigged.get("assetId")
    passed = bool(state.get("passed", True))
    name = packed.get("name") or rigged.get("name") or (state.get("motion") or {}).get("name") or ""
    summary = tr("{name} 已入库", name=name) if asset_id else tr("动作没有产出")
    if not passed:
        summary += tr("（审片未达标）")
    return {"assetId": asset_id, "passed": passed, "summary": summary,
            "issues": (state.get("audit") or {}).get("issues") or []}


DEFINITION = WorkflowDefinition(
    id="motion.standard",
    domain=DOMAIN,
    starts="action",
    default=True,
    label=tr("动作体检与导出"),
    summary=tr("检查当前动作，套到角色上逐帧审片，通过后入库并导出"),
    graphs={"main": GraphSpec(name="main", state=MotionState, entry="source", nodes=NODES)},
    stages=STAGES,
    key_stops=KEY_STOPS,
    every_stops=EVERY_STOPS,
    prepare=prepare,
    digest=digest,
)

registry.register(DEFINITION)
