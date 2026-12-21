from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import queue
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, StrictBool, StrictFloat, StrictInt
from starlette.concurrency import run_in_threadpool

from . import frame_notes, motion_doc, providers, scenes, sfx_engine, vfx_textures
from .i18n import current_locale, tr, use_locale
from .planner import (
    PlannerError,
    PlannerTimeoutError,
    PlannerUnavailableError,
    PlannerValidationError,
    get_humanoid_joints,
    plan_motion,
    plan_vfx,
    run_subprocess_bounded,
    sanitize_name,
    validate_finite_float,
    validate_finite_int,
    validate_hex_color,
    validate_prompt,
    validate_vec,
    validate_vfx_graph_input,
)
from .store import Problem

logger = logging.getLogger(__name__)

router = APIRouter(tags=["production"])

MAX_VIDEO_BYTES = 128 * 1024 * 1024
WORKER_COUNT = 2
DEFAULT_MAX_QUEUE = 32
BLENDER_TIMEOUT_SECONDS = float(os.environ.get("ASSET_STUDIO_BLENDER_TIMEOUT", "300") or 300.0)
MAX_VFX_BAKE_ITEMS = 32

JOB_ID_RE = re.compile(r"^[0-9a-fA-F]{16,64}$")
ASSET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
PART_NAME_RE = re.compile(r"^[\w\-. \u4e00-\u9fff]{1,64}$")

ALLOWED_BRIDGE_SCRIPTS = frozenset({"blender_refine.py", "blender_export_fbx.py", "blender_mcp_runner.py", "blender_assemble_runner.py", "blender_session_runner.py", "blender_fidelity_bench.py", "blender_deliver.py"})
ALLOWED_VIDEO_EXTS = frozenset({"mp4", "mov", "webm", "mkv", "avi", "m4v", "mpeg", "mpg"})
CONTENT_TYPE_TO_EXT = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "video/mpeg": ".mpeg",
}

REFINE_OP_ALIASES: dict[str, str] = {
    "normalize": "normalize",
    "normalize_height": "normalize",
    "height": "normalize",
    "set_height": "normalize",
    "resize": "normalize",
    "ground": "normalize",
    "center": "normalize",
    **dict.fromkeys(("quad_retopo", "retopo", "retopology", "remesh", "quad_remesh"), "quad_retopo"),
    "decimate": "decimate",
    "simplify": "decimate",
    "lod": "decimate",
    "smooth": "smooth",
    "shade_smooth": "smooth",
    "recalc_normals": "recalc_normals",
    "normals": "recalc_normals",
    "merge_vertices": "merge_vertices",
    "merge": "merge_vertices",
    "merge_by_distance": "merge_vertices",
    "weld": "merge_vertices",
    "smart_uv": "smart_uv",
    "uv": "smart_uv",
    "subdivide": "subdivide",
    "material_color": "material_color",
    "color": "material_color",
    "recolor": "material_color",
    "set_color": "material_color",
    "paint": "material_color",
    "tint": "material_color",
}
RATIO_REFINE_OPS = frozenset({"decimate"})
HEIGHT_REFINE_OPS = frozenset({"normalize"})
LEVELS_REFINE_OPS = frozenset({"subdivide", "smooth"})
DISTANCE_REFINE_OPS = frozenset({"merge_vertices"})
COLOR_REFINE_OPS = frozenset({"material_color"})
ALLOWED_REFINE_OPS = frozenset(REFINE_OP_ALIASES.keys())

_MANAGERS_LOCK = threading.Lock()


class ProductionError(RuntimeError):
    def __init__(self, user_message: str, detail: str = "") -> None:
        super().__init__(detail or user_message)
        self.user_message = user_message
        self.detail = detail


class QuadSolveError(ProductionError):
    """A geometric solver failure, distinct from a broken Blender installation."""


class BlenderTimeoutError(ProductionError):
    """The subprocess was terminated at the caller's wall time limit."""


class QueueFullError(ProductionError):
    pass


class ModelPromptRequest(BaseModel):
    prompt: str
    provider: Literal["meshy_api"] = "meshy_api"
    artStyle: str = "realistic"
    refine: bool = False


class RefineRequest(BaseModel):
    operation: str
    part: Optional[str] = None
    value: Optional[float] = None
    color: Optional[str] = None
    ratio: Optional[float] = None
    targetFaces: Optional[StrictInt] = None
    symmetry: Optional[StrictBool] = None
    preserveSharp: Optional[StrictBool] = None
    faceRetopo: Optional[StrictBool] = None
    transferWeights: Optional[StrictBool] = None
    targetTriangles: Optional[int] = None
    preserveUv: Optional[bool] = None
    bakeMaps: Optional[StrictBool] = None
    bakeResolution: Optional[StrictInt] = None
    cageExtrusion: Optional[StrictFloat] = None
    maxRayDistance: Optional[StrictFloat] = None
    useAutoCage: Optional[StrictBool] = None
    sharpAngle: Optional[StrictFloat] = None
    autoSmoothAngle: Optional[StrictFloat] = None
    mode: Optional[Literal["geometry", "shading"]] = None
    seamsFromSharp: Optional[StrictBool] = None
    averageScale: Optional[StrictBool] = None
    height: Optional[float] = None
    levels: Optional[int] = None
    distance: Optional[float] = None
    angle: Optional[float] = None
    margin: Optional[float] = None
    metallic: Optional[float] = None
    roughness: Optional[float] = None


class MotionTextRequest(BaseModel):
    prompt: str
    targetModelId: Optional[str] = None
    provider: Literal["auto", "agent_ik", "local_neural", "cloud_api"] = "auto"
    duration: Optional[float] = Field(default=None, gt=0.1, le=120.0)
    fps: float = Field(default=30.0, gt=1.0, le=120.0)
    seed: Optional[int] = None
    rootMotionMode: Literal["world", "in_place"] = "world"


class MotionEditRequest(BaseModel):
    clipIndex: int = Field(default=0, ge=0)
    joint: Optional[str] = None
    frame: Optional[int] = None
    rotation: Optional[list[Any]] = None
    speed: Optional[float] = None


class MotionRetargetRequest(BaseModel):
    modelId: str
    alignRestPose: bool = True
    groundFeet: bool = True
    loopBlendFrames: int = 0
    boneMap: Optional[dict[str, Any]] = None
    rigProfile: Optional[dict[str, Any]] = None
    socketConstraints: Optional[list[dict[str, Any]]] = None
    leftHandPose: Optional[str] = None
    rightHandPose: Optional[str] = None
    antiClip: bool = True


class MotionBoneMapRequest(BaseModel):
    boneMap: dict[str, str] = Field(default_factory=dict)
    skeletonStandard: Optional[str] = None
    rigType: Optional[Literal["humanoid", "quadruped", "winged", "multi_limb", "custom"]] = None
    rootBone: Optional[str] = None
    directPairs: Optional[dict[str, str]] = None
    chains: Optional[list[list[str]]] = None


class MotionTrimRequest(BaseModel):
    clipIndex: int = Field(default=0, ge=0)
    preserveRootMotion: bool = False
    startFrame: int = 0
    endFrame: Optional[int] = None
    loopBlendFrames: int = 0
    replaceSource: bool = False


class MotionStylizeRequest(BaseModel):
    speed: float = 1.0
    amplitude: float = 1.0
    armSpace: float = 0.0
    posture: float = 0.0
    rootMotionMode: Literal["in_place", "root_motion"] = "in_place"
    replaceSource: bool = False
    clipIndex: int = Field(default=0, ge=0)


class MotionSequenceClipItem(BaseModel):
    assetId: str
    clipIndex: int = Field(default=0, ge=0)
    speed: float = 1.0
    blendFrames: int = Field(default=8, ge=0)


class MotionSequenceRequest(BaseModel):
    name: Optional[str] = None
    clips: list[MotionSequenceClipItem] = Field(default_factory=list)
    loopBlendFrames: int = Field(default=0, ge=0)


class MotionExportRequest(BaseModel):
    motionId: Optional[str] = None
    motionIds: list[str] = Field(default_factory=list)
    format: Literal["fbx", "glb", "bvh"] = "fbx"
    skeletonStandard: Literal["source", "ue5", "unity", "mixamo"] = "source"
    fps: int = 30
    rootMotionMode: Literal["in_place", "root_motion"] = "in_place"
    onlyAnimation: bool = False
    modelId: Optional[str] = None
    name: Optional[str] = None
    expectedCredits: Optional[int] = Field(default=None, ge=0, le=10_000_000)


class MotionAttachWeaponRequest(BaseModel):
    weaponId: str
    gripPreset: str
    boneName: str
    offset: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotationDeg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    scale: float = 1.0
    gripFingers: bool = True
    autoPalmCenter: bool = True
    cleanSkirtArmWeights: bool = False
    armVertexGroups: Optional[list[str]] = None
    lowerVertexGroups: Optional[list[str]] = None
    fallbackVertexGroup: Optional[str] = None
    name: Optional[str] = None


class MotionAuditRequest(BaseModel):
    numFrames: int = 12
    makeMp4: bool = True
    includeHandCloseup: bool = True
    runLinter: bool = True
    fps: int = 30
    mannequin: Optional[Literal["female", "male"]] = None


class MotionPresetGenerateRequest(BaseModel):
    presetId: str
    targetModelId: Optional[str] = None


class MotionBlendRequest(BaseModel):
    clipIndex: int = Field(default=0, ge=0)
    baseAssetId: str
    overlayAssetId: str
    mask: Any = "upper_body"
    weight: float = 1.0
    name: Optional[str] = None


class MotionPackClipsRequest(BaseModel):
    rigAssetId: str
    clips: list[dict[str, Any]]
    name: Optional[str] = None


class CharacterAssemblySaveRequest(BaseModel):
    id: Optional[str] = None
    name: str
    rigAssetId: str
    clips: list[dict[str, Any]] = Field(default_factory=list)
    weapons: list[dict[str, Any]] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


class VfxBakeRequest(BaseModel):
    name: str
    items: list[dict[str, Any]]
    parentId: Optional[str] = None


# An older client may still send a baked `sheet`; it is ignored (every layer is drawn in 3D).
class VfxNativeRequest(VfxBakeRequest):
    expectedCredits: Optional[int] = Field(default=None, ge=0, le=10_000_000)


class VfxPlanRequest(BaseModel):
    mode: Literal["auto","local","ai"]="auto"
    prompt: str
    kind: str
    category: Optional[str] = None
    graph: dict[str, Any] | None = None


class VfxTextureSettings(BaseModel):
    layerId: vfx_textures.LayerId = "form0"
    strength: float = 1.0
    tile: float = 1.0
    alphaFromLuma: bool = True


class VfxTextureGenerateRequest(VfxTextureSettings):
    prompt: str
    kind: str | None = None
    color: str | None = None


class VfxTextureImportRequest(VfxTextureSettings):
    imagePath: str | None = None
    imageBase64: str | None = None
    label: str | None = None


class FrameNoteCreateRequest(BaseModel):
    frame: StrictInt
    comment: str
    itemId: str | None = None
    itemName: str | None = None
    layerId: vfx_textures.LayerId | None = None
    layerName: str | None = None
    beforeRevision: str | None = None
    scope: frame_notes.NoteScope = "vfx"


class FrameNoteProgressRequest(BaseModel):
    status: frame_notes.NoteStatus | None = None
    progress: str | None = None
    stepMessage: str | None = None
    reply: str | None = None
    beforeRevision: str | None = None
    afterRevision: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    tmp = target.parent / f".{target.name}.{secrets.token_hex(4)}.tmp"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        last_err: OSError | None = None
        for attempt in range(4):
            try:
                os.replace(tmp, target)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.015 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail=tr("无效的任务 ID"))
    return job_id.lower()


def _validate_asset_id(asset_id: str, label: str | None = None) -> str:
    if not isinstance(asset_id, str) or not ASSET_ID_RE.fullmatch(asset_id) or ".." in asset_id:
        raise HTTPException(status_code=400, detail=tr("无效的{label} ID", label=label or tr("资产")))
    return asset_id


def _check_existing_asset(store: Any, asset_id: str, label: str | None = None) -> dict[str, Any]:
    clean_id = _validate_asset_id(asset_id, label)
    try:
        return store.check_asset_access(clean_id)
    except HTTPException:
        raise
    except Problem as exc:
        if exc.code:
            raise
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=404, detail=tr("未找到指定的{label}", label=label or tr("资产"))) from exc


@contextmanager
def _open_existing_asset(store: Any, asset_id: str, label: str | None = None):
    clean_id = _validate_asset_id(asset_id, label)
    with ExitStack() as stack:
        try:
            p = stack.enter_context(store.open_asset_path(clean_id))
        except HTTPException:
            raise
        except Problem as exc:
            if exc.code:
                raise
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=404, detail=tr("未找到指定的{label}", label=label or tr("资产"))) from exc
        if not p.is_file():
            raise HTTPException(status_code=404, detail=tr("未找到指定的{label}文件", label=label or tr("资产")))
        yield p


def _resolve_existing_asset(store: Any, asset_id: str, label: str | None = None) -> Path:
    clean_id = _validate_asset_id(asset_id, label)
    try:
        p = Path(store.asset_path(clean_id))
    except HTTPException:
        raise
    except Problem as exc:
        if exc.code:
            raise
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=404, detail=tr("未找到指定的{label}", label=label or tr("资产"))) from exc
    if not p.is_file():
        raise HTTPException(status_code=404, detail=tr("未找到指定的{label}文件", label=label or tr("资产")))
    return p


def _make_stage_tempdir(store: Any, prefix: str) -> Path:
    stage_dir = Path(store.stage)
    stage_dir.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(stage_dir)))


def _import_asset(
    store: Any,
    file_path: Path,
    *,
    source: str,
    parent_id: str | None,
    operation: Mapping[str, Any],
    name: str,
    origin_presets: Sequence[str] | None = None,
    skeleton_standard: str | None = None,
    motion_category: str | None = None,
) -> dict[str, Any]:
    record = store.import_path(
        file_path,
        source=source,
        parent_id=parent_id,
        operation=dict(operation),
        name=name,
        origin_presets=origin_presets,
        skeleton_standard=skeleton_standard,
        motion_category=motion_category,
    )
    if not isinstance(record, Mapping):
        raise ProductionError(tr("资产入库返回格式异常"))
    return dict(record)


def find_blender_executable(store: Any = None) -> Path:
    from .editors import discover_editor

    info = discover_editor("blender", store=store, probe_version=False)
    if info["available"] and info["path"]:
        return Path(info["path"])
    raise ProductionError(
        info.get("detail")
        or tr("未找到本地 Blender，请在顶部「运行环境」中前往官网下载或手动选择 blender.exe")
    )


def find_bridge_script(script_name: str) -> Path:
    if script_name not in ALLOWED_BRIDGE_SCRIPTS:
        raise ProductionError(tr("请求的桥接脚本不在允许列表中"))
    bases: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bases.append(Path(meipass) / "bridges")
    bases.append(Path(__file__).resolve().parent.parent / "bridges")
    bases.append(Path.cwd() / "bridges")
    for base in bases:
        cand = base / script_name
        if cand.is_file():
            return cand
    raise ProductionError(tr("缺少 Blender 桥接脚本：{script_name}", script_name=script_name))


# The motion workshop's empty stage walks this clip: bundled and login-free, a demo, not a listed preset.
DEMO_WALK = {"name": "自然行走循环", "tags": ["CC0动捕", "52骨骼", "基础移动", "行走", "走路", "步态", "循环", "30FPS"]}


def find_mannequin_glb(gender: str) -> Path:
    clean = str(gender or "").strip().lower()
    if clean not in ("female", "male"):
        raise Problem(
            422,
            tr("无效的人偶参数 {gender}，仅支持 female 或 male", gender=gender),
            code="INVALID_MANNEQUIN",
            extra={"field": "mannequin", "value": gender, "allowed": ["female", "male"]},
        )
    return _bundled_mannequin_file(f"{clean}_mannequin.glb")


def find_demo_walk_glb() -> Path:
    return _bundled_mannequin_file("demo_walk_cycle.glb")


def _bundled_mannequin_file(filename: str) -> Path:
    bases: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bases.append(Path(meipass) / "bridges" / "mannequins")
    bases.append(Path(__file__).resolve().parent.parent / "bridges" / "mannequins")
    bases.append(Path.cwd() / "bridges" / "mannequins")
    for base in bases:
        cand = base / filename
        if cand.is_file():
            return cand
    raise ProductionError(tr("缺少内置人形白模文件：{filename}", filename=filename))


def _parse_astudio_result(stdout_text: str) -> dict[str, Any] | None:
    prefix = "ASTUDIO_RESULT "
    for line in reversed(stdout_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith(prefix):
            try:
                parsed = json.loads(stripped[len(prefix):])
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                pass
    return None


# What Blender needs from the daemon's environment to find its files, a display or GPU and the system
# fonts. Everything else (API keys, tokens, provider settings, proxies, the MCP connection) stays out:
# Blender runs Python the agent wrote.
_BLENDER_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TZ", "TMPDIR", "TMP", "TEMP", "DISPLAY", "WAYLAND_DISPLAY",
    "XAUTHORITY", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_SESSION_TYPE",
    "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "APPDATA", "LOCALAPPDATA",
    "USERPROFILE", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "OS", "HOMEDRIVE", "HOMEPATH", "COMPUTERNAME", "SHELL", "TERM",
})
_BLENDER_ENV_PREFIXES = (
    "LC_", "BLENDER", "LIBGL_", "MESA_", "__GL", "__NV", "NVIDIA_", "CUDA_", "OPTIX_", "HIP_", "ROCM_", "VK_",
    "SDL_", "FONTCONFIG_", "OCIO", "OMP_", "MKL_", "OPENBLAS_", "STUDIO_",
)


def blender_env(base: Mapping[str, str] | None = None, *, scratch: Path | None = None) -> dict[str, str]:
    """Isolate Blender credentials and keep temporary scenes on the job's volume."""
    source = os.environ if base is None else base
    env = {
        k: v for k, v in source.items()
        if k in _BLENDER_ENV_EXACT or k.upper() in _BLENDER_ENV_EXACT or k.startswith(_BLENDER_ENV_PREFIXES)
    }
    if scratch is not None:
        # Windows environment variable names are case-insensitive.
        keys = ("TEMP", "TMP", "TMPDIR")
        env = {k: v for k, v in env.items() if k.upper() not in keys}
        env.update(dict.fromkeys(keys, str(scratch.resolve())))
    return env


def _run_blender_script(script_name: str, script_args: list[str], *, cwd: Path, error_prefix: str,
                        timeout: float = BLENDER_TIMEOUT_SECONDS) -> str:
    blender_exe = find_blender_executable()
    bridge_script = find_bridge_script(script_name)
    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(bridge_script),
        "--",
        *script_args,
    ]
    # Windows can keep a file of the scene open for a moment after Blender is done; that must not hide the result.
    with tempfile.TemporaryDirectory(dir=cwd, prefix="as-b-", ignore_cleanup_errors=True) as scratch:
        try:
            rc, out, err, timed_out = run_subprocess_bounded(
                cmd,
                cwd=cwd,
                stdin_bytes=None,
                timeout=timeout,
                env=blender_env(scratch=Path(scratch)),
            )
        except OSError as exc:
            raise ProductionError(tr("启动 Blender 进程失败，请检查安装路径"), str(exc)) from exc

    stdout_text = out.decode("utf-8", errors="replace")
    if timed_out:
        raise BlenderTimeoutError(tr("{error_prefix}超时，请降低复杂度后重试", error_prefix=error_prefix))
    if rc != 0:
        parsed = _parse_astudio_result(stdout_text)
        if parsed and isinstance(parsed.get("error"), str):
            exc = QuadSolveError if parsed.get("code") == "quad_solve_failed" else ProductionError
            raise exc(tr("{error_prefix}失败：{error}", error_prefix=error_prefix, error=parsed['error']), parsed["error"])
        diag = (err or out).decode("utf-8", errors="replace").strip()[-500:]
        logger.warning("Blender failed (rc=%s): %s", rc, diag)
        raise ProductionError(tr("{error_prefix}失败，请检查参数或 Blender 环境", error_prefix=error_prefix), diag)
    return stdout_text


def _bake_revision_metadata(stdout_text: str) -> dict[str, Any]:
    report = _parse_astudio_result(stdout_text) or {}
    if report.get("op") == "quad_retopo":
        return {"retopology": report["details"], "limitations": report.get("limitations", [])}
    quality = report.get("details", {}).get("bakeQuality")
    if quality:
        return {"bakeQuality": quality, "limitations": report.get("limitations", [])}
    return {}


_MOTION_DERIVED_SUFFIX_RE = re.compile(r"(?:_(?:edited|trim|trimmed|stylized|edit))+$", re.IGNORECASE)


def _clean_motion_base_stem(raw_name: str | None, fallback: str = "motion") -> str:
    stem = Path(str(raw_name or fallback)).stem.strip()
    cleaned = _MOTION_DERIVED_SUFFIX_RE.sub("", stem).strip(" _-")
    return sanitize_name(cleaned or stem or fallback, fallback, max_len=52)


def _replace_source_if_requested(store: Any, old_id: str, new_record: Mapping[str, Any], replace_source: bool) -> None:
    if not replace_source:
        return
    new_id = str(new_record.get("id") or "")
    if new_id and new_id != old_id:
        try:
            store.delete_asset(old_id)
        except Exception as exc:
            logger.warning("replaceSource failed to delete old asset %s: %s", old_id, exc)


def _write_glb_result(result: Any, output_path: Path, error_prefix: str) -> Path:
    if isinstance(result, tuple) and result:
        result = result[0]
    if isinstance(result, (bytes, bytearray)):
        if not result:
            raise ProductionError(tr("{error_prefix}生成的 GLB 内容为空", error_prefix=error_prefix))
        output_path.write_bytes(bytes(result))
        return output_path
    if isinstance(result, (Path, str)):
        src = Path(result)
        if not src.is_file() or src.stat().st_size == 0:
            raise ProductionError(tr("{error_prefix}未生成有效的 GLB 文件", error_prefix=error_prefix))
        if src.resolve() != output_path.resolve():
            shutil.copy2(src, output_path)
        return output_path
    raise ProductionError(tr("{error_prefix}返回了无效的数据格式", error_prefix=error_prefix))


class ProductionJobManager:
    def __init__(self, store: Any, *, workers: int = WORKER_COUNT, max_queue: int | None = None) -> None:
        self.store = store
        self.store_root = Path(store.root).resolve()
        self.jobs_dir = self.store_root / "production" / "jobs"
        self.blobs_dir = self.store_root / "production" / "private_blobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)

        env_q = os.environ.get("ASSET_STUDIO_MAX_QUEUE")
        q_size = max_queue if max_queue is not None else DEFAULT_MAX_QUEUE
        if max_queue is None and env_q:
            try:
                q_size = max(1, min(128, int(env_q)))
            except ValueError:
                q_size = DEFAULT_MAX_QUEUE

        self._max_queue = max(1, int(q_size))
        self._workers_count = max(1, int(workers))
        self._instance_id = secrets.token_hex(12)
        self._lock = threading.RLock()
        self._active_ids: set[str] = set()
        self._pending_count = 0
        self._stop_event = threading.Event()
        self._queue: queue.Queue[tuple[str, Callable[[], dict[str, Any]], str]] = queue.Queue(maxsize=self._max_queue)

        self._reconcile_abandoned_jobs()
        self._threads: list[threading.Thread] = []
        for idx in range(self._workers_count):
            t = threading.Thread(target=self._worker_loop, name=f"assetstudio-prod-worker-{idx + 1}", daemon=True)
            t.start()
            self._threads.append(t)

    def _job_file(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def _read_job_raw(self, job_id: str) -> dict[str, Any] | None:
        path = self._job_file(job_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _write_job_raw(self, job_id: str, record: dict[str, Any]) -> None:
        _atomic_write_json(self._job_file(job_id), record)

    def _mark_abandoned(self, job_id: str, record: dict[str, Any]) -> dict[str, Any]:
        now = _utc_now_iso()
        updated = dict(record)
        updated["status"] = "failed"
        updated["error"] = tr("服务重启导致任务中断，请重新提交")
        updated["abandoned"] = True
        updated["updatedAt"] = now
        updated["finishedAt"] = now
        updated["instanceId"] = self._instance_id
        try:
            self._write_job_raw(job_id, updated)
        except Exception as exc:
            logger.warning("Failed to persist abandoned status for job %s: %s", job_id, exc)
        return updated

    def _reconcile_abandoned_jobs(self) -> None:
        try:
            entries = list(self.jobs_dir.glob("*.json"))
        except OSError:
            return
        for path in entries:
            stem = path.stem
            if not JOB_ID_RE.fullmatch(stem):
                continue
            record = self._read_job_raw(stem)
            if not record:
                continue
            if record.get("status") in ("queued", "running") and record.get("instanceId") != self._instance_id:
                self._mark_abandoned(stem, record)

    def submit(self, kind: str, fn: Callable[[], dict[str, Any]]) -> str:
        from . import projects

        job_id = secrets.token_hex(16)
        locale = current_locale()  # the worker thread outlives the request: carry its language
        ctx = projects.copy_project_context(self.store)
        now = _utc_now_iso()
        record = {
            "jobId": job_id,
            "kind": kind,
            "status": "queued",
            "createdAt": now,
            "updatedAt": now,
            "instanceId": self._instance_id,
        }
        with self._lock:
            if self._pending_count >= self._max_queue:
                raise QueueFullError(tr("当前生成任务队列已满，请稍后再试"))
            self._write_job_raw(job_id, record)
            try:
                self._queue.put_nowait((job_id, fn, locale, ctx))
            except queue.Full as exc:
                try:
                    self._job_file(job_id).unlink(missing_ok=True)
                except OSError:
                    pass
                raise QueueFullError(tr("当前生成任务队列已满，请稍后再试")) from exc
            self._pending_count += 1
            self._active_ids.add(job_id)
        return job_id

    def get_status(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            record = self._read_job_raw(job_id)
            if record is None:
                return None
            if (
                record.get("status") in ("queued", "running")
                and job_id not in self._active_ids
                and record.get("instanceId") != self._instance_id
            ):
                record = self._mark_abandoned(job_id, record)
        return self._format_public_record(record)

    @staticmethod
    def _format_public_record(record: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "jobId": record.get("jobId"),
            "kind": record.get("kind"),
            "status": record.get("status"),
            "createdAt": record.get("createdAt"),
            "updatedAt": record.get("updatedAt"),
        }
        if record.get("startedAt"):
            out["startedAt"] = record["startedAt"]
        if record.get("finishedAt"):
            out["finishedAt"] = record["finishedAt"]
        if record.get("abandoned"):
            out["abandoned"] = True
        if record.get("status") == "succeeded" and record.get("asset") is not None:
            out["asset"] = record["asset"]
        if record.get("status") == "failed" and record.get("error"):
            out["error"] = record["error"]
            if record.get("errorCode"):
                out["errorCode"] = record["errorCode"]
        return out

    def _update_record(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            record = self._read_job_raw(job_id) or {"jobId": job_id, "createdAt": _utc_now_iso()}
            record.update(updates)
            record["updatedAt"] = _utc_now_iso()
            record["instanceId"] = self._instance_id
            self._write_job_raw(job_id, record)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id, fn, locale, ctx = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            with self._lock:
                self._pending_count = max(0, self._pending_count - 1)
            self._update_record(job_id, status="running", startedAt=_utc_now_iso())

            with use_locale(locale):
                try:
                    asset = ctx.run(fn)
                    self._update_record(
                        job_id,
                        status="succeeded",
                        asset=asset,
                        error=None,
                        finishedAt=_utc_now_iso(),
                    )
                except (PlannerError, ProductionError, Problem) as exc:
                    logger.warning("Production job %s failed: %s", job_id, exc)
                    self._update_record(
                        job_id,
                        status="failed",
                        error=str(exc) if isinstance(exc, Problem) else exc.user_message,
                        errorCode=getattr(exc, "code", None),
                        finishedAt=_utc_now_iso(),
                    )
                except Exception as exc:
                    logger.exception("Unexpected error in production job %s", job_id)
                    self._update_record(
                        job_id,
                        status="failed",
                        error=tr("任务执行发生内部错误：{error_type}", error_type=type(exc).__name__),
                        finishedAt=_utc_now_iso(),
                    )
                finally:
                    with self._lock:
                        self._active_ids.discard(job_id)
                    self._queue.task_done()


def _get_store(request: Request) -> Any:
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(status_code=500, detail=tr("资产存储服务未初始化"))
    return store


def _get_manager(request: Request) -> ProductionJobManager:
    store = _get_store(request)
    store_root = Path(store.root).resolve()
    with _MANAGERS_LOCK:
        existing = getattr(request.app.state, "_production_job_manager", None)
        if isinstance(existing, ProductionJobManager) and existing.store_root == store_root and existing.store is store:
            return existing
        manager = ProductionJobManager(store)
        request.app.state._production_job_manager = manager
        return manager


def _submit_or_http(manager: ProductionJobManager, kind: str, fn: Callable[[], dict[str, Any]]) -> dict[str, str]:
    try:
        job_id = manager.submit(kind, fn)
    except QueueFullError as exc:
        raise HTTPException(status_code=429, detail=exc.user_message) from exc
    except Exception as exc:
        logger.exception("Failed to enqueue production job")
        raise HTTPException(status_code=500, detail=tr("提交任务失败，请稍后重试")) from exc
    return {"jobId": job_id}


def _build_refine_args(body: RefineRequest) -> dict[str, Any]:
    raw_op = (body.operation or "").strip().lower()
    if raw_op not in REFINE_OP_ALIASES:
        raise HTTPException(status_code=400, detail=tr("不支持的精修操作类型"))
    op = REFINE_OP_ALIASES[raw_op]

    args: dict[str, Any] = {"op": op}
    if body.part is not None and body.part.strip():
        part = body.part.strip()
        if not PART_NAME_RE.fullmatch(part):
            raise HTTPException(status_code=400, detail=tr("部件名称包含非法字符或过长"))
        args["part"] = part

    try:
        if body.color is not None and body.color.strip():
            args["color"] = validate_hex_color(body.color)
        if body.ratio is not None:
            args["ratio"] = validate_finite_float(body.ratio, 0.01, 1.0, "ratio")
        if body.targetFaces is not None:
            args["targetFaces"] = validate_finite_int(body.targetFaces, 500, 150000, "targetFaces")
        for name in ("symmetry", "preserveSharp", "faceRetopo", "transferWeights"):
            if (value := getattr(body, name)) is not None:
                args[name] = value
        if body.targetTriangles is not None:
            args["targetTriangles"] = validate_finite_int(body.targetTriangles, 100, 2_000_000, "targetTriangles")
        if body.preserveUv is not None:
            args["preserveUv"] = bool(body.preserveUv)
        if body.bakeMaps is not None:
            args["bakeMaps"] = body.bakeMaps
        if body.bakeResolution is not None:
            args["bakeResolution"] = validate_finite_int(body.bakeResolution, 512, 4096, "bakeResolution")
        for name in ("cageExtrusion", "maxRayDistance"):
            value = getattr(body, name)
            if value is not None:
                args[name] = validate_finite_float(value, 0.0, 1000.0, name)
        if body.sharpAngle is not None and body.autoSmoothAngle is not None:
            raise HTTPException(status_code=400, detail="Specify only one of sharpAngle and autoSmoothAngle")
        angle = body.sharpAngle if body.sharpAngle is not None else body.autoSmoothAngle
        if angle is not None:
            args["sharpAngle"] = validate_finite_float(angle, 0.0, 180.0, "sharpAngle")
        for name in ("useAutoCage", "seamsFromSharp", "averageScale"):
            value = getattr(body, name)
            if value is not None:
                args[name] = value
        if body.mode is not None:
            args["mode"] = body.mode
        if body.height is not None:
            args["height"] = validate_finite_float(body.height, 0.05, 100.0, "height")
        if body.levels is not None:
            max_lvl = 2 if op == "subdivide" else 20
            args["levels"] = validate_finite_int(body.levels, 1, max_lvl, "levels")
        if body.distance is not None:
            args["distance"] = validate_finite_float(body.distance, 1e-7, 0.1, "distance")
        if body.angle is not None:
            args["angle"] = validate_finite_float(body.angle, 1.0, 89.0, "angle")
        if body.margin is not None:
            args["margin"] = validate_finite_float(body.margin, 0.0, 0.5, "margin")
        if body.metallic is not None:
            args["metallic"] = validate_finite_float(body.metallic, 0.0, 1.0, "metallic")
        if body.roughness is not None:
            args["roughness"] = validate_finite_float(body.roughness, 0.0, 1.0, "roughness")

        if body.value is not None:
            if op in RATIO_REFINE_OPS and "ratio" not in args and "targetTriangles" not in args:
                if body.value > 1.0:
                    args["targetTriangles"] = validate_finite_int(int(round(body.value)), 100, 2_000_000, "value")
                else:
                    args["ratio"] = validate_finite_float(body.value, 0.01, 1.0, "value")
            elif op in HEIGHT_REFINE_OPS and "height" not in args:
                args["height"] = validate_finite_float(body.value, 0.05, 100.0, "value")
            elif op in LEVELS_REFINE_OPS and "levels" not in args:
                max_lvl = 2 if op == "subdivide" else 20
                args["levels"] = int(round(validate_finite_float(body.value, 1.0, float(max_lvl), "value")))
            elif op in DISTANCE_REFINE_OPS and "distance" not in args:
                args["distance"] = validate_finite_float(body.value, 1e-7, 0.1, "value")
            else:
                validate_finite_float(body.value, -1000.0, 1000.0, "value")
    except PlannerValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.user_message) from exc

    if raw_op == "shade_smooth" and ("levels" in args or "mode" in args):
        args["mode"] = "shading"
    if op in COLOR_REFINE_OPS and "color" not in args:
        raise HTTPException(status_code=400, detail=tr("该精修操作需要提供有效的 #RRGGBB 颜色值"))
    return args


def _refine_timeout(args: dict) -> dict:
    if args["op"] == "quad_retopo":
        # Several independent native solves plus six 4K CPU bakes can exceed a short edit job.
        return {"timeout": float(os.environ.get("ASSET_STUDIO_BLENDER_TIMEOUT", "1800") or 1800)}
    return {}


def _prepare_refine_payload(
    args: dict, source: Path, folder: Path, *, store: Any | None = None, asset_id: str | None = None
) -> dict:
    if args["op"] == "quad_retopo" and args.get("faceRetopo"):
        from .face_retopo import detect_face_landmarks_for_glb
        detect_face_landmarks_for_glb(
            source, folder, blender_exe=find_blender_executable(), store=store, asset_id=asset_id
        )
        return {**args, "faceGuidePath": str(folder / "face_guide.json")}
    return args


def _quad_suffix(args: dict) -> str:
    count = args.get("targetFaces", 12000)
    budget = f"{count // 1000}k" if count % 1000 == 0 else str(count)
    return f"quad{budget}" + ("_face" if args.get("faceRetopo") else "")


def _build_motion_edit_params(body: MotionEditRequest) -> dict[str, Any]:
    params: dict[str, Any] = {}
    try:
        if body.joint is not None and body.joint.strip():
            joint = body.joint.strip()
            params["joint"] = joint
            params["frame"] = validate_finite_int(0 if body.frame is None else body.frame, 0, 100000, "frame")
            if body.rotation is None:
                raise HTTPException(status_code=400, detail=tr("编辑关节姿态时必须提供 rotation 三维角度"))
            params["rotation"] = validate_vec(body.rotation, 3, -360.0, 360.0, "rotation")
        elif body.rotation is not None or body.frame is not None:
            raise HTTPException(status_code=400, detail=tr("指定 frame 或 rotation 时必须提供有效的 joint"))

        if body.speed is not None:
            params["speed"] = validate_finite_float(body.speed, 0.1, 5.0, "speed")
        elif "joint" in params:
            params["speed"] = 1.0
    except PlannerValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.user_message) from exc

    if not params:
        raise HTTPException(status_code=400, detail=tr("请至少提供有效的骨骼编辑参数或速度倍率"))
    return params


def _validate_vfx_bake_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(items, list) or not items:
        raise HTTPException(status_code=400, detail=tr("特效烘焙项列表不能为空"))
    if len(items) > MAX_VFX_BAKE_ITEMS:
        raise HTTPException(status_code=400, detail=tr("特效烘焙项数量超过上限（最多 {n} 项）", n=MAX_VFX_BAKE_ITEMS))

    cleaned_items: list[dict[str, Any]] = []
    for idx, raw_item in enumerate(items):
        if not isinstance(raw_item, Mapping):
            raise HTTPException(status_code=400, detail=tr("第 {index} 个特效项格式无效", index=idx + 1))
        kind = raw_item.get("kind")
        if not isinstance(kind, str) or not kind.strip() or len(kind.strip()) > 64:
            raise HTTPException(status_code=400, detail=tr("第 {index} 个特效项缺少有效的 kind", index=idx + 1))
        raw_graph = raw_item.get("graph") if raw_item.get("graph") is not None else raw_item.get("vfx")
        if not isinstance(raw_graph, dict) or not raw_graph.get("design") or not raw_graph.get("layers"):
            raise HTTPException(status_code=400, detail=tr("需要组合特效图"))
        try:
            graph = validate_vfx_graph_input(raw_graph)
        except PlannerValidationError as exc:
            raise HTTPException(status_code=400, detail=tr("第 {index} 个特效项：{user_message}", index=idx + 1, user_message=exc.user_message)) from exc

        item_clean: dict[str, Any] = {"kind": kind.strip(), "graph": graph}
        if isinstance(raw_item.get("name"), str) and raw_item["name"].strip():
            item_clean["name"] = sanitize_name(raw_item["name"], f"vfx_{idx + 1}", max_len=60)
        if isinstance(raw_item.get("category"), str) and raw_item["category"].strip():
            item_clean["category"] = raw_item["category"].strip()[:64]
        if isinstance(raw_item.get("description"), str):
            item_clean["description"] = raw_item["description"].strip()[:300]
        if isinstance(raw_item.get("id"), str) and ASSET_ID_RE.fullmatch(raw_item["id"]):
            item_clean["id"] = raw_item["id"]
        if isinstance(raw_item.get("assetId"), str) and raw_item["assetId"].strip():
            item_clean["assetId"] = raw_item["assetId"].strip()[:80]
        if isinstance(raw_item.get("previewOnly"), bool):
            item_clean["previewOnly"] = raw_item["previewOnly"]
        if isinstance(raw_item.get("visible"), bool):
            item_clean["visible"] = raw_item["visible"]
        if isinstance(raw_item.get("enabled"), bool):
            item_clean["enabled"] = raw_item["enabled"]
        if raw_item.get("anchor") == "preview":
            item_clean["anchor"] = "preview"
        try:
            if raw_item.get("color") is not None:
                item_clean["color"] = validate_hex_color(raw_item["color"])
            for axis in ("x", "y", "z"):
                if raw_item.get(axis) is not None:
                    item_clean[axis] = validate_finite_float(raw_item[axis], -10000.0, 10000.0, axis)
            if raw_item.get("startFrame") is not None:
                item_clean["startFrame"] = validate_finite_int(raw_item["startFrame"], 0, 179, "startFrame")
            if raw_item.get("intensity") is not None:
                item_clean["intensity"] = validate_finite_float(raw_item["intensity"], 0.0, 50.0, "intensity")
            if raw_item.get("scale") is not None:
                item_clean["scale"] = validate_finite_float(raw_item["scale"], 0.01, 100.0, "scale")
            rot = raw_item.get("rotation")
            if isinstance(rot, (int, float)) and not isinstance(rot, bool):
                item_clean["rotation"] = validate_finite_float(rot, -36000.0, 36000.0, "rotation")
            elif isinstance(rot, list):
                item_clean["rotation"] = validate_vec(rot, 3, -360.0, 360.0, "rotation")
        except PlannerValidationError as exc:
            raise HTTPException(status_code=400, detail=tr("第 {index} 个特效项：{user_message}", index=idx + 1, user_message=exc.user_message)) from exc
        cleaned_items.append(item_clean)
    return cleaned_items


def _infer_video_ext(raw_name: str | None, content_type: str | None) -> str:
    if raw_name:
        suffix = Path(raw_name).suffix.lower().lstrip(".")
        if suffix in ALLOWED_VIDEO_EXTS:
            return f".{suffix}"
    if content_type:
        mime = content_type.split(";", 1)[0].strip().lower()
        if mime in CONTENT_TYPE_TO_EXT:
            return CONTENT_TYPE_TO_EXT[mime]
    return ".mp4"


def generate_model_asset(store: Any, prompt: str, provider: str = "meshy_api",
                         art_style: str = "realistic", *, refine: bool = False,
                         local_source: str = "model") -> dict[str, Any]:
    prompt = validate_prompt(prompt)
    if provider != "meshy_api":
        raise Problem(422, tr("仅支持 Meshy API 生成；本地 3D 建模请使用 Agent 建模任务（/production/agent-model/start）。"))
    tmp_dir = _make_stage_tempdir(store, "prod_model_")
    try:
        output_glb_path = tmp_dir / "output.glb"
        operation: dict[str, Any] = {}
        providers.generate_meshy_glb(store, prompt, art_style, output_glb_path,
                                     refine=refine, provenance=operation)
        return _import_asset(store, output_glb_path, source="meshy", parent_id=None,
                             operation=operation, name=sanitize_name(prompt, tr("Meshy 模型")))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.get("/production/providers")
def read_providers(request: Request) -> dict[str, Any]:
    return {"providers": providers.list_providers(_get_store(request))}


@router.post("/production/providers/config")
async def configure_provider_endpoint(request: Request) -> dict[str, Any]:
    # FastAPI's default validation errors echo the submitted input, which may contain a key.
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=422, detail=tr("供应商配置必须为 JSON")) from None
    if not isinstance(body, dict) or "apiKey" not in body:
        raise HTTPException(status_code=422, detail=tr("请提供 provider 和 apiKey 字段"))
    updated = await run_in_threadpool(providers.configure_provider, _get_store(request),
                                      body.get("provider"), body["apiKey"])
    return {"providers": updated}


@router.post("/production/model")
async def create_model_job(body: ModelPromptRequest, request: Request) -> dict[str, str]:
    try:
        prompt = validate_prompt(body.prompt)
    except PlannerValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.user_message) from exc
    store = _get_store(request)
    return _submit_or_http(_get_manager(request), "model",
                           lambda: generate_model_asset(store, prompt, body.provider, body.artStyle, refine=body.refine))


@router.post("/production/refine/{id}")
async def create_refine_job(id: str, body: RefineRequest, request: Request) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    asset_id = _validate_asset_id(id, tr("源模型资产"))
    _check_existing_asset(store, asset_id, tr("源模型资产"))
    refine_args = _build_refine_args(body)

    def _run() -> dict[str, Any]:
        tmp_dir = _make_stage_tempdir(store, "prod_refine_")
        try:
            with _open_existing_asset(store, asset_id, tr("源模型资产")) as source_path:
                input_sha256 = _sha256_file(source_path)
                output_glb_path = tmp_dir / "output.glb"
                payload = _prepare_refine_payload(refine_args, source_path, tmp_dir, store=store, asset_id=asset_id)
                json_arg_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                stdout = _run_blender_script(
                    "blender_refine.py",
                    [str(source_path), str(output_glb_path), json_arg_str],
                    cwd=tmp_dir,
                    error_prefix=tr("Blender 精修模型"),
                    **_refine_timeout(refine_args),
                )
            if not output_glb_path.is_file() or output_glb_path.stat().st_size == 0:
                raise ProductionError(tr("Blender 精修未生成有效的模型文件"))
            if refine_args["op"] == "decimate" and "targetTriangles" in refine_args:
                tris_k = refine_args["targetTriangles"]
                tag_suffix = f"lod_{tris_k // 1000}k" if tris_k >= 1000 else f"lod_{tris_k}"
            else:
                tag_suffix = _quad_suffix(refine_args) if refine_args["op"] == "quad_retopo" else refine_args["op"]
            out_name = sanitize_name(f"{Path(store.asset(asset_id)['name']).stem[:59 - len(tag_suffix)]}_{tag_suffix}", "refined_model", max_len=60)
            operation = {
                "kind": "refine",
                "parentId": asset_id,
                "inputSha256": input_sha256,
                "params": refine_args,
                **_bake_revision_metadata(stdout),
            }
            return _import_asset(
                store,
                output_glb_path,
                source="refine",
                parent_id=asset_id,
                operation=operation,
                name=out_name,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "refine", _run)


@router.post("/production/motion/text")
async def create_motion_text_job(body: MotionTextRequest, request: Request) -> dict[str, str]:
    try:
        prompt = validate_prompt(body.prompt)
    except PlannerValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.user_message) from exc

    store = _get_store(request)
    manager = _get_manager(request)
    target_id = _validate_asset_id(body.targetModelId, tr("目标角色资产")) if body.targetModelId else None
    if target_id:
        _check_existing_asset(store, target_id, tr("目标角色资产"))

    def _run() -> dict[str, Any]:
        try:
            from core_daemon import motion_t2m
        except Exception as exc:
            raise ProductionError(tr("动作生成引擎模块不可用"), str(exc)) from exc

        t2m_req = motion_t2m.T2MRequest(
            prompt=prompt,
            duration=body.duration,
            fps=body.fps,
            seed=body.seed,
            root_motion_mode=body.rootMotionMode,
        )
        try:
            t2m_res = motion_t2m.generate_text_motion(t2m_req, provider=body.provider, store=store)
        except PlannerError as exc:
            raise ProductionError(exc.user_message, str(exc)) from exc
        except motion_t2m.T2MProviderError as exc:
            raise ProductionError(str(exc), exc.detail) from exc
        except Exception as exc:
            raise ProductionError(tr("文本动作生成失败，请检查动作描述"), str(exc)) from exc

        tmp_dir = _make_stage_tempdir(store, "prod_motion_text_")
        try:
            output_glb_path = _write_glb_result(t2m_res.glb_bytes, tmp_dir / "motion.glb", tr("文本动作生成"))
            plan_meta = t2m_res.metadata.get("plan")
            kin_meta = t2m_res.metadata.get("kinematics")
            if target_id:
                from core_daemon import motion_edit
                target_meta = store.asset(target_id)
                with _open_existing_asset(store, target_id, tr("目标角色资产")) as target_path:
                    retargeted_bytes = motion_edit.retarget_motion(
                        output_glb_path,
                        target_path,
                        align_rest_pose=True,
                        ground_feet=True,
                        loop_blend_frames=6,
                        store=store,
                        target_asset_id=target_id,
                        source_skeleton_standard=t2m_res.skeleton_standard,
                    )
                output_glb_path = _write_glb_result(retargeted_bytes, tmp_dir / "motion_retargeted.glb", tr("文本动作重定向"))
                op_ret: dict[str, Any] = {
                    "kind": "motion_text_retarget",
                    "prompt": prompt,
                    "provider": t2m_res.provider,
                    "modelId": target_id,
                }
                if plan_meta is not None:
                    op_ret["plan"] = plan_meta
                if kin_meta is not None:
                    op_ret["kinematics"] = kin_meta
                rec = _import_asset(
                    store,
                    output_glb_path,
                    source="motion",
                    parent_id=target_id,
                    operation=op_ret,
                    name=f"{Path(target_meta['name']).stem}_{t2m_res.name}.glb",
                    skeleton_standard=target_meta.get("skeletonStandard"),
                    motion_category=t2m_res.motion_category,
                )
                motion_doc.copy_rig_profile(store, target_id, rec["id"])
                return rec
            operation: dict[str, Any] = {
                "kind": "motion_text",
                "prompt": prompt,
                "provider": t2m_res.provider,
            }
            if plan_meta is not None:
                operation["plan"] = plan_meta
            if kin_meta is not None:
                operation["kinematics"] = kin_meta
            return _import_asset(
                store,
                output_glb_path,
                source="motion",
                parent_id=None,
                operation=operation,
                name=t2m_res.name,
                skeleton_standard=t2m_res.skeleton_standard,
                motion_category=t2m_res.motion_category,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "motion_text", _run)


def import_video_motion(
    store: Any, video: Path, *, name: str, foot_lock: bool, source: str = "motion",
    original_filename: str | None = None, digest: str | None = None,
    input_blob: str | None = None, content_type: str | None = None,
    backend: str = "auto", root_motion_mode: str = "auto",
) -> dict[str, Any]:
    """One extraction, quality report and asset import for uploads, workflow and MCP."""
    from .store import file_digest
    try:
        from . import motion_engine, motion_mocap
    except ImportError as exc:
        raise ProductionError(tr("视频动捕引擎模块不可用"), str(exc)) from exc
    if not video.is_file():
        raise ProductionError(tr("原始参考视频文件已缺失"))
    operation = {
        "kind": "motion_video", "name": name, "originalFilename": original_filename or video.name,
        "footLock": foot_lock, "backend": backend, "rootMotionMode": root_motion_mode,
        "inputSha256": digest or file_digest(video), "inputBytes": video.stat().st_size,
    }
    if input_blob is not None:
        operation.update(inputBlob=input_blob, contentType=(content_type or "").split(";", 1)[0].strip())
    if source == "mcp":
        operation["sourceFile"] = video.name
    try:
        if backend == "auto" and root_motion_mode == "auto":
            data = motion_engine.video_motion_glb(video, foot_lock=foot_lock)
        else:
            data = motion_engine.video_motion_glb(
                video, foot_lock=foot_lock, backend=backend, root_motion_mode=root_motion_mode
            )
    except (motion_engine.InsufficientPoseError, motion_mocap.MocapBackendError) as exc:
        raise ProductionError(str(exc)) from exc
    except Exception as exc:
        raise ProductionError(tr("视频动作提取失败，请检查视频清晰度与人物可见性"), str(exc)) from exc
    tmp_dir = _make_stage_tempdir(store, "motion_video_")
    try:
        out = _write_glb_result(data, tmp_dir / "video_motion.glb", tr("视频动作提取"))
        operation.update(motion_engine.motion_quality.quality_summary(data))
        return _import_asset(
            store, out, source=source, parent_id=None, operation=operation, name=name,
            skeleton_standard="assetstudio_engine",
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post("/production/motion/video")
async def create_motion_video_job(
    request: Request,
    name: Optional[str] = Query(default=None),
    footLock: bool = Query(default=True),
    backend: str = Query(default="auto"),
    rootMotionMode: str = Query(default="auto"),
) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)

    content_length_raw = request.headers.get("content-length")
    if content_length_raw:
        try:
            if int(content_length_raw) > MAX_VIDEO_BYTES:
                raise HTTPException(status_code=413, detail=tr("视频文件超过 128 MiB 大小限制"))
        except ValueError:
            pass

    content_type = request.headers.get("content-type")
    ext = _infer_video_ext(name, content_type)
    display_name = sanitize_name(Path(name).stem if name else "video_motion", "video_motion", max_len=60)
    original_filename = sanitize_name(Path(name).name if name else f"video{ext}", f"video{ext}", max_len=80)

    stage_dir = Path(store.stage)
    stage_dir.mkdir(parents=True, exist_ok=True)
    tmp_upload = stage_dir / f".video_upload_{secrets.token_hex(8)}{ext}"
    hasher = hashlib.sha256()
    total_bytes = 0
    try:
        with tmp_upload.open("wb") as fh:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail=tr("视频文件超过 128 MiB 大小限制"))
                hasher.update(chunk)
                fh.write(chunk)
            fh.flush()
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail=tr("上传的视频内容为空"))

        sha256_hex = hasher.hexdigest()
        blob_dir = manager.blobs_dir / sha256_hex[:2]
        blob_dir.mkdir(parents=True, exist_ok=True)
        blob_path = blob_dir / f"{sha256_hex}{ext}"
        if not blob_path.is_file():
            os.replace(tmp_upload, blob_path)
        else:
            tmp_upload.unlink(missing_ok=True)
    except HTTPException:
        tmp_upload.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_upload.unlink(missing_ok=True)
        logger.exception("Failed receiving video upload")
        raise HTTPException(status_code=500, detail=tr("接收视频数据失败")) from exc

    rel_blob_path = str(blob_path.relative_to(manager.store_root)).replace("\\", "/")

    def _run() -> dict[str, Any]:
        return import_video_motion(
            store, blob_path, name=display_name, foot_lock=bool(footLock), original_filename=original_filename,
            digest=sha256_hex, input_blob=rel_blob_path, content_type=content_type,
            backend=backend, root_motion_mode=rootMotionMode,
        )

    return _submit_or_http(manager, "motion_video", _run)


@router.post("/production/motion/edit/{id}")
async def create_motion_edit_job(id: str, body: MotionEditRequest, request: Request) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    asset_id = _validate_asset_id(id, tr("动作资产"))
    _check_existing_asset(store, asset_id, tr("动作资产"))
    params = _build_motion_edit_params(body)

    def _run() -> dict[str, Any]:
        try:
            from core_daemon import motion_edit
        except Exception as exc:
            raise ProductionError(tr("动作编辑模块不可用"), str(exc)) from exc

        tmp_dir = _make_stage_tempdir(store, "prod_motion_edit_")
        try:
            src_meta = store.asset(asset_id)
            with _open_existing_asset(store, asset_id, tr("动作资产")) as source_path:
                input_sha256 = _sha256_file(source_path)
                try:
                    glb_bytes = motion_edit.edit_motion(
                        source_path, dict(params), clip_index=body.clipIndex, store=store, asset_id=asset_id
                    )
                except Problem:
                    raise
                except Exception as exc:
                    raise ProductionError(tr("动作编辑处理失败，请检查骨骼与帧参数"), str(exc)) from exc
            output_glb_path = _write_glb_result(glb_bytes, tmp_dir / "edited_motion.glb", tr("动作编辑"))
            out_name = sanitize_name(f"{Path(src_meta['name']).stem}_edit", "edited_motion", max_len=60)
            operation = {
                "kind": "motion_edit",
                "clipIndex": body.clipIndex,
                "parentId": asset_id,
                "inputSha256": input_sha256,
                "params": params,
            }
            rec = _import_asset(
                store,
                output_glb_path,
                source="motion",
                parent_id=asset_id,
                operation=operation,
                name=out_name,
                skeleton_standard=src_meta.get("skeletonStandard"),
                motion_category=src_meta.get("motionCategory"),
            )
            motion_doc.copy_rig_profile(store, asset_id, rec["id"])
            return rec
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "motion_edit", _run)


@router.get("/production/motion/analyze/{motionId}")
async def analyze_motion_endpoint(motionId: str, request: Request, clipIndex: int = Query(0, ge=0)) -> dict:
    from . import motion_edit

    store = _get_store(request)
    _check_existing_asset(store, motionId, tr("动作资产"))

    def _analyze() -> dict:
        with _open_existing_asset(store, motionId, tr("动作资产")) as path:
            return motion_edit.analyze_motion_clip(path, clip_index=clipIndex, store=store, asset_id=motionId)

    try:
        return await run_in_threadpool(_analyze)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/production/motion/doc/{motionId}")
async def read_motion_document(motionId: str, request: Request, clipIndex: int = Query(0, ge=0)) -> motion_doc.MotionDocumentModel:
    from . import motion_edit

    store = _get_store(request)
    _check_existing_asset(store, motionId, tr("动作资产"))
    saved = await run_in_threadpool(motion_doc.load_doc, store, motionId, clipIndex)
    if saved is not None:
        return saved

    def _default_doc() -> motion_doc.MotionDocumentModel:
        with _open_existing_asset(store, motionId, tr("动作资产")) as path:
            return motion_edit.default_motion_document(path, motionId, clipIndex, store=store)

    try:
        return await run_in_threadpool(_default_doc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/production/motion/doc/{motionId}/commit")
async def commit_motion_document(motionId: str, body: motion_doc.MotionDocumentModel, request: Request) -> dict[str, str]:
    from . import motion_edit

    store = _get_store(request)
    _check_existing_asset(store, motionId, tr("动作资产"))
    if body.assetId != motionId:
        raise HTTPException(status_code=422, detail="Document assetId must match the motion ID")

    def save_revision() -> int:
        with _open_existing_asset(store, motionId, tr("动作资产")) as path:
            if body.autoPhysics and "contacts" not in body.model_fields_set:
                body.contacts = motion_edit.default_motion_document(path, motionId, body.clipIndex, body.fps, store=store).contacts
            else:
                motion_edit._select_animation(motion_edit._load_glb(path).gltf, body.clipIndex)
        return motion_doc.save_doc(store, body)

    try:
        revision = await run_in_threadpool(save_revision)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    def compile_revision() -> dict[str, Any]:
        with _open_existing_asset(store, motionId, tr("动作资产")) as path:
            data = motion_edit.apply_motion_document(path, body.model_dump(), store=store, asset_id=motionId)
        source = store.asset(motionId)
        base_stem = _clean_motion_base_stem(source.get("name"), "motion")
        out_name = f"{base_stem}.glb" if body.replaceSource else f"{base_stem}_edited.glb"
        compiled = store.import_bytes(
            data,
            out_name,
            source="motion",
            parent_id=motionId,
            category=source.get("category"),
            tags=source.get("tags") or None,
            operation={
                "kind": "motion_document_commit",
                "parentId": motionId,
                "clipIndex": body.clipIndex,
                "revision": revision,
                "replaceSource": bool(body.replaceSource),
            },
            skeleton_standard=source.get("skeletonStandard"),
            motion_category=source.get("motionCategory"),
        )
        motion_doc.copy_rig_profile(store, motionId, compiled["id"])
        if body.replaceSource and compiled.get("id") and compiled["id"] != motionId:
            try:
                migrated = body.model_copy(update={"assetId": compiled["id"], "replaceSource": False})
                motion_doc.save_doc(store, migrated)
            except Exception as exc:
                logger.warning("Failed to migrate motion_doc to %s: %s", compiled["id"], exc)
            _replace_source_if_requested(store, motionId, compiled, True)
        return compiled

    return _submit_or_http(_get_manager(request), "motion_document_commit", compile_revision)


@router.get("/production/motion/rig-map/{modelId}")
async def read_motion_rig_map(modelId: str, request: Request) -> dict[str, Any]:
    """Inspect target rigged model skeleton and return explicit saved/VRM/standard rig mapping plus spatial proposal."""
    from core_daemon import motion_edit

    store = _get_store(request)
    model_id = _validate_asset_id(modelId, tr("目标模型资产"))
    _check_existing_asset(store, model_id, tr("目标模型资产"))

    def _inspect() -> dict[str, Any]:
        with _open_existing_asset(store, model_id, tr("目标模型资产")) as model_path:
            info = motion_edit.inspect_target_rig(model_path, store=store, asset_id=model_id)
        return {"modelId": model_id, **info}

    try:
        return await run_in_threadpool(_inspect)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/production/motion/rig-map/{modelId}")
async def save_motion_rig_map(modelId: str, body: MotionBoneMapRequest, request: Request) -> dict[str, Any]:
    """Save explicit bone mapping and/or skeleton standard for a target model."""
    from core_daemon import motion_edit

    store = _get_store(request)
    model_id = _validate_asset_id(modelId, tr("目标模型资产"))
    _check_existing_asset(store, model_id, tr("目标模型资产"))

    def _save() -> dict[str, Any]:
        skel_std: str | None = None
        if body.skeletonStandard is not None:
            cleaned_std = body.skeletonStandard.strip()
            if cleaned_std and cleaned_std not in motion_edit.KNOWN_SKELETON_STANDARDS:
                raise Problem(
                    422,
                    tr(
                        "未知的骨架标准 {standard}，可选值：{allowed}",
                        standard=cleaned_std,
                        allowed=", ".join(sorted(motion_edit.KNOWN_SKELETON_STANDARDS)),
                    ),
                    code="INVALID_SKELETON_STANDARD",
                    extra={"skeletonStandard": cleaned_std, "allowed": sorted(motion_edit.KNOWN_SKELETON_STANDARDS)},
                )
            skel_std = cleaned_std
            store.update_asset_meta(model_id, skeleton_standard=cleaned_std)

        existing_profile = motion_doc.load_rig_profile(store, model_id)
        has_v2_fields = any(
            v is not None for v in (body.rigType, body.rootBone, body.directPairs, body.chains, body.skeletonStandard)
        )
        if has_v2_fields or existing_profile is not None:
            payload = {
                "version": 2,
                "rigType": body.rigType or (existing_profile.get("rigType") if existing_profile else "humanoid"),
                "skeletonStandard": (
                    (skel_std or None)
                    if body.skeletonStandard is not None
                    else (existing_profile.get("skeletonStandard") if existing_profile else None)
                ),
                "rootBone": (
                    body.rootBone
                    if body.rootBone is not None
                    else (existing_profile.get("rootBone") if existing_profile else None)
                ),
                "slotMap": dict(body.boneMap),
                "directPairs": (
                    dict(body.directPairs)
                    if body.directPairs is not None
                    else (dict(existing_profile.get("directPairs") or {}) if existing_profile else {})
                ),
                "chains": (
                    list(body.chains)
                    if body.chains is not None
                    else (list(existing_profile.get("chains") or []) if existing_profile else [])
                ),
            }
            motion_doc.save_bone_map(store, model_id, payload)
        else:
            motion_doc.save_bone_map(store, model_id, body.boneMap)

        with _open_existing_asset(store, model_id, tr("目标模型资产")) as model_path:
            info = motion_edit.inspect_target_rig(model_path, store=store, asset_id=model_id)
        return {"modelId": model_id, **info}

    try:
        return await run_in_threadpool(_save)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/production/motion/preview/{motionId}")
async def preview_motion_on_mannequin(
    motionId: str,
    request: Request,
    mannequin: Optional[str] = Query(default=None),
    modelId: Optional[str] = Query(default=None),
    leftHandPose: Optional[str] = Query(default=None),
    rightHandPose: Optional[str] = Query(default=None),
    antiClip: bool = Query(default=True),
    speed: float = Query(default=1.0, ge=0.25, le=3.0),
    amplitude: float = Query(default=1.0, ge=0.3, le=1.8),
    armSpace: float = Query(default=0.0, ge=-0.5, le=1.0),
    posture: float = Query(default=0.0, ge=-0.5, le=0.5),
    rootMotionMode: Optional[Literal["in_place", "root_motion"]] = Query(default=None),
) -> Response:
    """Retarget a motion clip onto an explicitly chosen mannequin (`female`/`male`) or rigged model."""
    from core_daemon import motion_edit

    store = _get_store(request)
    target_model_id = _validate_asset_id(modelId, tr("目标模型资产")) if modelId else None
    if target_model_id is None:
        if not mannequin:
            raise Problem(
                422,
                tr("预览需要显式指定 modelId 或 mannequin（female / male）"),
                code="MANNEQUIN_REQUIRED",
                extra={"allowed": ["female", "male"]},
            )
        find_mannequin_glb(mannequin)
    eff_left_pose = motion_edit.validate_hand_pose(leftHandPose, "leftHandPose")
    eff_right_pose = motion_edit.validate_hand_pose(rightHandPose, "rightHandPose")

    target_protected = False
    if target_model_id:
        target_protected = bool(_check_existing_asset(store, target_model_id, tr("目标模型资产")).get("protected"))
    motion_protected = False
    if motionId == "sample-walk-cycle":
        motion_meta = DEMO_WALK
    else:
        motion_meta = _check_existing_asset(store, motionId, tr("动作资产"))
        motion_protected = bool(motion_meta.get("protected"))
    has_slider_style = (
        abs(float(speed) - 1.0) > 0.01
        or abs(float(amplitude) - 1.0) > 0.01
        or abs(float(armSpace)) > 0.01
        or abs(float(posture)) > 0.01
    )
    needs_stylize = has_slider_style or (rootMotionMode is not None)
    disk_cache = (not motion_protected) and (not target_protected) and (not has_slider_style)

    def _build_or_load() -> bytes:
        with ExitStack() as stack:
            target_model_path: Path | bytes | None = (
                (
                    motion_edit.GlbBytes(store.read_asset_bytes(target_model_id, purpose="internal"), target_model_id)
                    if target_protected
                    else stack.enter_context(_open_existing_asset(store, target_model_id, tr("目标模型资产")))
                )
                if target_model_id else None
            )
            is_demo = motionId == "sample-walk-cycle"
            motion_path: Path | bytes = (
                find_demo_walk_glb()
                if is_demo
                else (
                    motion_edit.GlbBytes(store.read_asset_bytes(motionId, purpose="internal"), motionId)
                    if motion_protected
                    else stack.enter_context(_open_existing_asset(store, motionId, tr("动作资产")))
                )
            )
            rm_sig = f"_{rootMotionMode}" if rootMotionMode is not None else ""
            pose_sig = f"{eff_left_pose or 'none'}_{eff_right_pose or 'none'}_{'ac1' if antiClip else 'ac0'}{rm_sig}"

            m_hash = (_sha256_file(motion_path) if isinstance(motion_path, Path) else hashlib.sha256(motion_path).hexdigest())[:16]
            cache_dir = Path(store.root) / "production" / "mannequin_cache"
            if disk_cache:
                cache_dir.mkdir(parents=True, exist_ok=True)
            saved_profile: dict[str, Any] | None = None
            target_std: str | None = None
            if target_model_path is not None and target_model_id is not None:
                saved_profile = motion_doc.load_rig_profile(store, target_model_id)
                t_meta = store.asset(target_model_id)
                b_hash = (
                    _sha256_file(target_model_path)
                    if isinstance(target_model_path, Path)
                    else hashlib.sha256(target_model_path).hexdigest()
                )[:12]
                map_sig = hashlib.sha256(
                    json.dumps(
                        {"profile": saved_profile or {}, "std": t_meta.get("skeletonStandard") or ""},
                        sort_keys=True,
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()[:8]
                target_path: Path | bytes = target_model_path
                cache_file = cache_dir / f"v6_{m_hash}_model_{b_hash}_{map_sig}_{pose_sig}.glb"
            else:
                assert mannequin is not None
                target_path = find_mannequin_glb(mannequin)
                target_std = "assetstudio_mannequin"
                b_hash = _sha256_file(target_path)[:8]
                cache_file = cache_dir / f"v6_{m_hash}_{mannequin}_{b_hash}_{pose_sig}.glb"
            if disk_cache and cache_file.is_file() and cache_file.stat().st_size > 1024:
                return cache_file.read_bytes()

            src_asset_id = None if is_demo else motionId
            src_std = "quaternius_ual" if is_demo else None
            effective_motion: Path | bytes = motion_path
            if needs_stylize:
                styled_bytes = motion_edit.stylize_motion(
                    motion_path,
                    speed=float(speed),
                    amplitude=float(amplitude),
                    arm_space=float(armSpace),
                    posture=float(posture),
                    root_motion_mode=rootMotionMode if rootMotionMode is not None else "root_motion",
                    store=store if src_asset_id else None,
                    asset_id=src_asset_id,
                    skeleton_standard=src_std,
                )
                effective_motion = motion_edit.GlbBytes(styled_bytes, f"{motionId}_styled")
            try:
                glb_bytes = motion_edit.retarget_motion(
                    effective_motion,
                    target_path,
                    align_rest_pose=True,
                    ground_feet=True,
                    loop_blend_frames=0,
                    rig_profile=saved_profile,
                    left_hand_pose=eff_left_pose,
                    right_hand_pose=eff_right_pose,
                    anti_clip=bool(antiClip),
                    store=store,
                    source_asset_id=src_asset_id,
                    source_skeleton_standard=src_std,
                    target_asset_id=target_model_id,
                    target_skeleton_standard=target_std,
                )
            except Problem:
                raise
            except Exception as exc:
                logger.warning("Preview retarget failed for %s (model=%s): %s", motionId, target_model_id, exc)
                raise HTTPException(
                    status_code=422,
                    detail=tr("预览重定向失败，请先配置骨架映射或选择骨架标准：{exc}", exc=exc),
                ) from exc
            if disk_cache:
                folder = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=store.stage, prefix="motion_preview_")))
                tmp_out = folder / "preview.glb"
                tmp_out.write_bytes(glb_bytes)
                tmp_out.replace(cache_file)
            return glb_bytes

    try:
        data = await run_in_threadpool(_build_or_load)
    except ProductionError as exc:
        raise HTTPException(status_code=500, detail=exc.user_message) from exc
    return Response(content=data, media_type="model/gltf-binary", headers={"Cache-Control": "no-store"})


def retarget_motion_bytes(store: Any, motion_id: str, model_id: str, motion_path: Path, model_path: Path,
                          options: dict[str, Any]) -> bytes:
    """Retarget a motion onto a model with its saved rig profile and explicit hand poses."""
    from core_daemon import motion_edit

    raw_bm = options.get("boneMap")
    explicit_profile = options.get("rigProfile")
    left = motion_edit.validate_hand_pose(options.get("leftHandPose"), "leftHandPose")
    right = motion_edit.validate_hand_pose(options.get("rightHandPose"), "rightHandPose")
    extra_kwargs: dict[str, Any] = {}
    if options.get("socketConstraints"):
        extra_kwargs["socket_constraints"] = options["socketConstraints"]
    if explicit_profile:
        extra_kwargs["rig_profile"] = explicit_profile
    return motion_edit.retarget_motion(
        motion_path,
        model_path,
        align_rest_pose=bool(options.get("alignRestPose")),
        ground_feet=bool(options.get("groundFeet")),
        loop_blend_frames=max(0, int(options.get("loopBlendFrames") or 0)),
        bone_map=raw_bm or None,
        left_hand_pose=left,
        right_hand_pose=right,
        anti_clip=bool(options.get("antiClip")),
        store=store,
        source_asset_id=motion_id,
        target_asset_id=model_id,
        **extra_kwargs,
    )


@router.post("/production/motion/retarget/{motionId}")
async def create_motion_retarget_job(
    motionId: str,
    body: MotionRetargetRequest,
    request: Request,
) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    motion_id = _validate_asset_id(motionId, tr("动作资产"))
    model_id = _validate_asset_id(body.modelId, tr("目标模型资产"))
    _check_existing_asset(store, motion_id, tr("动作资产"))
    _check_existing_asset(store, model_id, tr("目标模型资产"))

    def _run() -> dict[str, Any]:
        try:
            pass
        except Exception as exc:
            raise ProductionError(tr("动作重定向模块不可用"), str(exc)) from exc

        tmp_dir = _make_stage_tempdir(store, "prod_motion_retarget_")
        try:
            model_meta = store.asset(model_id)
            motion_meta = store.asset(motion_id)
            with _open_existing_asset(store, motion_id, tr("动作资产")) as motion_path, \
                    _open_existing_asset(store, model_id, tr("目标模型资产")) as model_path:
                motion_sha256 = _sha256_file(motion_path)
                model_sha256 = _sha256_file(model_path)
                try:
                    glb_bytes = retarget_motion_bytes(
                        store, motion_id, model_id, motion_path, model_path, body.model_dump()
                    )
                except Problem:
                    raise
                except Exception as exc:
                    raise ProductionError(tr("动作重定向失败，请确认目标模型包含兼容骨骼"), str(exc)) from exc
            output_glb_path = _write_glb_result(glb_bytes, tmp_dir / "retargeted_motion.glb", tr("动作重定向"))
            model_stem = Path(str(model_meta.get("name") or "model")).stem
            motion_stem = Path(str(motion_meta.get("name") or "motion")).stem
            out_name = sanitize_name(f"{model_stem[:32]}_{motion_stem[:24]}", "retargeted_motion", max_len=60)
            operation = {
                "kind": "motion_retarget",
                "parentId": model_id,
                "motionId": motion_id,
                "modelId": model_id,
                "motionSha256": motion_sha256,
                "modelSha256": model_sha256,
                "alignRestPose": body.alignRestPose,
                "groundFeet": body.groundFeet,
                "loopBlendFrames": max(0, body.loopBlendFrames),
            }
            rec = _import_asset(
                store,
                output_glb_path,
                source="motion",
                parent_id=model_id,
                operation=operation,
                name=out_name,
                origin_presets=store.combined_origin_presets(motion_id, model_id) or None,
                skeleton_standard=model_meta.get("skeletonStandard"),
                motion_category=motion_meta.get("motionCategory"),
            )
            motion_doc.copy_rig_profile(store, model_id, rec["id"])
            try:
                store.update_asset_meta(rec["id"], category="character_anim", tags=["IK动作"])
                rec["category"] = "character_anim"
            except Exception:
                pass
            return rec
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "motion_retarget", _run)


@router.post("/production/motion/mirror/{id}")
async def create_motion_mirror_job(id: str, request: Request) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    asset_id = _validate_asset_id(id, tr("动作资产"))
    _check_existing_asset(store, asset_id, tr("动作资产"))

    def _run() -> dict[str, Any]:
        from core_daemon import motion_edit
        tmp_dir = _make_stage_tempdir(store, "prod_motion_mirror_")
        try:
            src_meta = store.asset(asset_id)
            with _open_existing_asset(store, asset_id, tr("动作资产")) as source_path:
                try:
                    glb_bytes = motion_edit.mirror_motion(source_path, store=store, asset_id=asset_id)
                except Problem:
                    raise
                except Exception as exc:
                    raise ProductionError(tr("动作左右镜像失败"), str(exc)) from exc
            output_glb_path = _write_glb_result(glb_bytes, tmp_dir / "mirrored.glb", tr("动作左右镜像"))
            src_name = Path(src_meta["name"]).stem
            rec = _import_asset(
                store,
                output_glb_path,
                source="motion",
                parent_id=asset_id,
                operation={"kind": "motion_mirror", "parentId": asset_id},
                name=f"{src_name}_mirrored.glb",
                skeleton_standard=src_meta.get("skeletonStandard"),
                motion_category=src_meta.get("motionCategory"),
            )
            motion_doc.copy_rig_profile(store, asset_id, rec["id"])
            return rec
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "motion_mirror", _run)


@router.post("/production/motion/trim/{id}")
async def create_motion_trim_job(id: str, body: MotionTrimRequest, request: Request) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    asset_id = _validate_asset_id(id, tr("动作资产"))
    _check_existing_asset(store, asset_id, tr("动作资产"))

    def _run() -> dict[str, Any]:
        from core_daemon import motion_edit
        tmp_dir = _make_stage_tempdir(store, "prod_motion_trim_")
        try:
            with _open_existing_asset(store, asset_id, tr("动作资产")) as source_path:
                try:
                    glb_bytes = motion_edit.trim_and_loop_motion(
                        source_path,
                        start_frame=max(0, int(body.startFrame)),
                        end_frame=None if body.endFrame is None else max(1, int(body.endFrame)),
                        clip_index=body.clipIndex,
                        preserve_root_motion=body.preserveRootMotion,
                        loop_blend_frames=max(0, int(body.loopBlendFrames)),
                        store=store,
                        asset_id=asset_id,
                    )
                except Problem:
                    raise
                except Exception as exc:
                    raise ProductionError(tr("动作裁切与循环混合失败"), str(exc)) from exc
            out_glb = _write_glb_result(glb_bytes, tmp_dir / "trimmed_motion.glb", tr("动作裁切"))
            source_meta = store.asset(asset_id)
            base_stem = _clean_motion_base_stem(source_meta.get("name"), "trimmed_motion")
            out_name = f"{base_stem}.glb" if body.replaceSource else f"{base_stem}_trim.glb"
            rec = store.import_path(
                out_glb,
                source="motion",
                parent_id=asset_id,
                category=source_meta.get("category"),
                tags=source_meta.get("tags") or None,
                operation={
                    "kind": "motion_trim",
                    "clipIndex": body.clipIndex,
                    "preserveRootMotion": body.preserveRootMotion,
                    "parentId": asset_id,
                    "startFrame": body.startFrame,
                    "endFrame": body.endFrame,
                    "loopBlendFrames": body.loopBlendFrames,
                    "replaceSource": bool(body.replaceSource),
                },
                name=out_name,
                skeleton_standard=source_meta.get("skeletonStandard"),
                motion_category=source_meta.get("motionCategory"),
            )
            motion_doc.copy_rig_profile(store, asset_id, rec["id"])
            _replace_source_if_requested(store, asset_id, rec, bool(body.replaceSource))
            return rec
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "motion_trim", _run)


@router.post("/production/motion/attach-weapon/{id}")
async def create_motion_attach_weapon_job(
    id: str, body: MotionAttachWeaponRequest, request: Request
) -> dict[str, str]:
    from core_daemon import motion_tools

    store = _get_store(request)
    manager = _get_manager(request)
    asset_id = _validate_asset_id(id, tr("角色资产"))
    _check_existing_asset(store, asset_id, tr("角色资产"))
    weapon_id = _validate_asset_id(body.weaponId, tr("武器资产"))
    _check_existing_asset(store, weapon_id, tr("武器资产"))
    offset_v = motion_tools._validate_vec3(body.offset, "offset")
    rot_v = motion_tools._validate_vec3(body.rotationDeg, "rotationDeg")
    if body.gripPreset.strip().lower() not in motion_tools.ALLOWED_GRIP_PRESETS:
        raise Problem(
            422,
            tr(
                "无效的握持预设 {grip}，可选值：{allowed}",
                grip=body.gripPreset,
                allowed=", ".join(motion_tools.ALLOWED_GRIP_PRESETS),
            ),
            code="INVALID_GRIP_PRESET",
        )
    if not body.boneName.strip():
        raise Problem(422, tr("请提供明确的目标挂载骨骼名称或骨架槽位（boneName）"), code="BONE_REQUIRED")

    def _run() -> dict[str, Any]:
        try:
            res = motion_tools.attach_weapon_to_rig(
                store,
                asset_id,
                weapon_asset_id=weapon_id,
                grip_preset=body.gripPreset,
                bone_name=body.boneName,
                offset=offset_v,
                rotation_deg=rot_v,
                scale=max(0.05, min(10.0, float(body.scale))),
                grip_fingers=bool(body.gripFingers),
                auto_palm_center=bool(body.autoPalmCenter),
                clean_skirt_arm_weights=bool(body.cleanSkirtArmWeights),
                arm_vertex_groups=body.armVertexGroups,
                lower_vertex_groups=body.lowerVertexGroups,
                fallback_vertex_group=body.fallbackVertexGroup,
                name=body.name,
            )
            return res["asset"]
        except Problem:
            raise
        except Exception as exc:
            raise ProductionError(tr("角色骨骼武器挂装失败"), str(exc)) from exc

    return _submit_or_http(manager, "motion_attach_weapon", _run)


@router.post("/production/motion/audit/{id}")
async def run_motion_audit_endpoint(id: str, body: MotionAuditRequest, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    asset_id = _validate_asset_id(id, tr("动作资产"))
    _check_existing_asset(store, asset_id, tr("动作资产"))
    from core_daemon import motion_tools
    try:
        return await asyncio.to_thread(
            motion_tools.render_motion_audit,
            store,
            asset_id,
            num_frames=body.numFrames,
            make_mp4=body.makeMp4,
            include_hand_closeup=body.includeHandCloseup,
            run_linter=body.runLinter,
            fps=body.fps,
            mannequin=body.mannequin,
        )
    except Problem:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=tr("动作审片渲染失败: {exc}", exc=exc)) from exc


@router.get("/production/motion/audit-file/{auditId}/{filename}")
def get_motion_audit_file(auditId: str, filename: str, request: Request):
    store = _get_store(request)
    if not re.fullmatch(r"[A-Za-z0-9._-]{4,80}", auditId) or filename not in (
        "front34_sheet.png",
        "side_sheet.png",
        "hand_closeup_sheet.png",
        "motion_audit.mp4",
    ):
        raise HTTPException(status_code=400, detail=tr("无效的审片文件路径"))
    path = (store.root / "motion_audits" / auditId / filename).resolve()
    root = (store.root / "motion_audits").resolve()
    if root not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail=tr("审片文件不存在"))
    media_type = "video/mp4" if filename.endswith(".mp4") else "image/png"
    return FileResponse(path, media_type=media_type)


@router.get("/notes")
def list_frame_notes(
    request: Request,
    status: frame_notes.NoteStatus | None = None,
    scope: frame_notes.NoteScope | None = None,
    project: str | None = None,
) -> dict:
    return {"notes": frame_notes.list_notes(_get_store(request), status=status, scope=scope, project=project)}


@router.get("/notes/events")
async def frame_note_events(request: Request) -> StreamingResponse:
    store = _get_store(request)

    async def stream():
        with frame_notes.subscribe(root=store.root) as events:
            yield ": keepalive\n\n"
            while True:
                try:
                    event = await asyncio.wait_for(events.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                else:
                    data = json.dumps(event["payload"], ensure_ascii=False, separators=(",", ":"))
                    yield f"event: {event['type']}\ndata: {data}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/notes")
def create_frame_note(body: FrameNoteCreateRequest, request: Request) -> dict:
    note = frame_notes.create_note(
        _get_store(request), frame=body.frame, comment=body.comment, item_id=body.itemId,
        item_name=body.itemName, layer_id=body.layerId, layer_name=body.layerName,
        before_revision=body.beforeRevision, scope=body.scope,
    )
    return {"ok": True, "note": note}


@router.post("/notes/{note_id}/progress")
def update_frame_note(note_id: str, body: FrameNoteProgressRequest, request: Request) -> dict:
    note = frame_notes.update_note(
        _get_store(request), note_id, status=body.status, progress=body.progress,
        step_message=body.stepMessage, reply=body.reply, before_revision=body.beforeRevision,
        after_revision=body.afterRevision,
    )
    return {"ok": True, "note": note}


@router.post("/notes/{note_id}/delete")
def delete_frame_note(note_id: str, request: Request) -> dict:
    return frame_notes.delete_note(_get_store(request), note_id)


@router.post("/vfx/textures/generate")
def generate_layer_texture(body: VfxTextureGenerateRequest, request: Request) -> dict:
    texture = vfx_textures.generate_vfx_texture(
        _get_store(request), prompt=body.prompt, kind=body.kind, color=body.color, layer_id=body.layerId,
        strength=body.strength, tile=body.tile, alpha_from_luma=body.alphaFromLuma,
    )
    return {"ok": True, "texture": texture}


@router.post("/vfx/textures/import")
def import_layer_texture(body: VfxTextureImportRequest, request: Request) -> dict:
    texture = vfx_textures.import_vfx_texture(
        _get_store(request), image_path=body.imagePath, image_base64=body.imageBase64, label=body.label,
        layer_id=body.layerId, strength=body.strength, tile=body.tile, alpha_from_luma=body.alphaFromLuma,
    )
    return {"ok": True, "texture": texture}


@router.get("/vfx/textures/{texture_id}")
def get_layer_texture(texture_id: str, request: Request) -> FileResponse:
    if not re.fullmatch(r"[0-9a-f]{16}", texture_id):
        raise Problem(422, tr("无效的贴图 ID"))
    path = vfx_textures.texture_directory(_get_store(request)) / f"{texture_id}.png"
    if not path.is_file():
        raise Problem(404, tr("找不到指定的贴图"))
    return FileResponse(path, media_type="image/png")


@router.post("/production/vfx/source")
async def open_vfx_source(body: dict[str, Any]):
    from . import vfx_delivery
    if body.get("previewOnly") or (isinstance(body.get("graph"), dict) and body["graph"].get("previewWatermarked")):
        raise Problem(402, tr("请先解锁正式特效"))
    source={k:body[k] for k in ("name","kind","color","category","description","tags","graph") if k in body}
    source.setdefault("name",tr("导入特效"))
    source.setdefault("color","#ffffff")
    source["graph"] = await run_in_threadpool(vfx_delivery.editable_graph, source)
    return {**source,"planner":"import"}


@router.post("/production/vfx/review")
async def review_vfx(body: dict[str, Any]):
    from .vfx_raster import review
    try:
        graph=validate_vfx_graph_input(body.get("graph"))
        if not graph.get("design"):raise HTTPException(400,tr("需要组合特效图"))
        return await run_in_threadpool(review,graph)
    except PlannerValidationError as exc:
        raise HTTPException(400,exc.user_message) from exc


@router.post("/production/vfx/native/{target}")
async def native_vfx_package(target: Literal["godot", "unity", "unreal"], body: VfxNativeRequest, request: Request):
    from . import paid_export, vfx_native

    store = _get_store(request)
    if len(body.items) != 1:
        raise Problem(422, tr("请先选择一个特效"))
    raw_item = body.items[0] if isinstance(body.items[0], dict) else {}
    item, = _validate_vfx_bake_items(body.items)
    export_auth = paid_export.authorize_export(
        store,
        target=f"vfx_{target}",
        vfx_items=[raw_item, item],
        expected_credits=body.expectedCredits,
    )
    content = await run_in_threadpool(
        vfx_native.package,
        item,
        target,
        licence=export_auth.licence,
        licence_until=export_auth.licence_until,
        account_code=export_auth.account_code,
        perpetual_after_months=0 if export_auth.contains_paid else export_auth.perpetual_after_months,
    )
    content = export_auth.apply_export_bytes(content, family="vfx")
    return Response(content, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="AssetStudio-{target}.zip"'})


def _authorized_effect(store, body):
    from . import preset_store
    from .scenes import _item_paid_origin

    if len(body.items) != 1:
        raise Problem(422, tr("请先选择一个特效"))
    item, = _validate_vfx_bake_items(body.items)
    paid_origin = _item_paid_origin(body.items[0] if isinstance(body.items[0], dict) else {}) or _item_paid_origin(item)
    if paid_origin:
        preset_store.require_live_grant(paid_origin)
    return item


@router.post("/production/vfx/bake")
async def create_vfx_bake_job(body: VfxBakeRequest, request: Request) -> dict[str, str]:
    from . import preset_store
    from .scenes import _item_paid_origin

    store = _get_store(request)
    manager = _get_manager(request)
    if not isinstance(body.name, str) or not body.name.strip():
        raise HTTPException(status_code=400, detail=tr("特效名称不能为空"))
    clean_name = sanitize_name(body.name, "vfx_baked", max_len=60)
    cleaned_items = _validate_vfx_bake_items(body.items)
    paid_origins: list[str] = []
    for raw_item, cleaned_item in zip(body.items, cleaned_items):
        origin = _item_paid_origin(raw_item if isinstance(raw_item, dict) else {}) or _item_paid_origin(cleaned_item)
        if origin:
            preset_store.require_live_grant(origin)
            paid_origins.append(origin)

    parent_id: str | None = None
    if body.parentId is not None and body.parentId.strip():
        parent_id = _validate_asset_id(body.parentId.strip(), tr("父级资产"))
        _check_existing_asset(store, parent_id, tr("父级资产"))

    def _run() -> dict[str, Any]:
        try:
            from core_daemon import vfx_export
        except Exception as exc:
            raise ProductionError(tr("特效烘焙导出模块不可用"), str(exc)) from exc

        ext = getattr(vfx_export, "DEFAULT_EXT", None) or getattr(vfx_export, "OUTPUT_EXT", None) or ".glb"
        if not isinstance(ext, str) or not re.fullmatch(r"\.[A-Za-z0-9]{1,8}", ext):
            ext = ".glb"

        tmp_dir = _make_stage_tempdir(store, "prod_vfx_bake_")
        try:
            from . import commercial

            target_path = tmp_dir / f"{sanitize_name(clean_name, 'vfx', max_len=40)}{ext}"
            lic = commercial.licence_info(store)
            try:
                result = vfx_export.compile_vfx(cleaned_items, target_path, licence=lic["licence"], licence_until=lic["licenceUntil"])
            except Exception as exc:
                raise ProductionError(tr("特效烘焙编译失败，请检查特效参数配置"), str(exc)) from exc

            final_path = target_path
            if isinstance(result, (Path, str)) and Path(result).is_file():
                final_path = Path(result)
            elif isinstance(result, (bytes, bytearray)) and result and not target_path.is_file():
                target_path.write_bytes(bytes(result))
                final_path = target_path

            if not final_path.is_file() or final_path.stat().st_size == 0:
                raise ProductionError(tr("特效烘焙未生成有效的输出文件"))

            operation = {
                "kind": "vfx_bake",
                "name": clean_name,
                "itemCount": len(cleaned_items),
                "items": (
                    [
                        {
                            "id": it.get("id"),
                            "kind": it.get("kind"),
                            "name": it.get("name"),
                            "originPreset": it.get("originPreset"),
                        }
                        for it in cleaned_items
                    ]
                    if paid_origins
                    else cleaned_items
                ),
            }
            if parent_id is not None:
                operation["parentId"] = parent_id
            return _import_asset(
                store,
                final_path,
                source="vfx",
                parent_id=parent_id,
                operation=operation,
                name=clean_name,
                origin_presets=paid_origins or None,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "vfx_bake", _run)


@router.get("/production/jobs/{jobId}")
async def get_production_job(jobId: str, request: Request) -> dict[str, Any]:
    clean_id = _validate_job_id(jobId)
    manager = _get_manager(request)
    status = manager.get_status(clean_id)
    if status is None:
        raise HTTPException(status_code=404, detail=tr("未找到对应的任务记录"))
    return status


@router.post("/production/vfx")
async def plan_vfx_sync(body: VfxPlanRequest, request: Request = None) -> dict[str, Any]:
    try:
        return await run_in_threadpool(plan_vfx, body.prompt, body.kind, body.category, body.graph,
                                       mode=body.mode, store=_get_store(request) if request else None)
    except PlannerValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.user_message) from exc
    except PlannerUnavailableError as exc:
        raise HTTPException(status_code=503, detail=exc.user_message) from exc
    except PlannerTimeoutError as exc:
        raise HTTPException(status_code=504, detail=exc.user_message) from exc
    except PlannerError as exc:
        raise HTTPException(status_code=502, detail=exc.user_message) from exc
    except Exception as exc:
        logger.exception("Unexpected error during synchronous VFX planning")
        raise HTTPException(status_code=500, detail=tr("特效规划服务发生内部错误，请稍后重试")) from exc


def get_production_status(store: Any = None) -> dict[str, Any]:
    from .editors import list_editors

    editors = list_editors(store, probe_version=True)

    video_ok = False
    face_ok = False
    video_detail = ""
    try:
        import cv2  # noqa: F401
        import mediapipe as mp
        video_ok = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
        face_ok = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
        video_detail = f"mediapipe {getattr(mp, '__version__', '')}".strip() if video_ok else tr("缺少 solutions.pose")
    except Exception as exc:
        video_detail = str(exc)

    return {
        "editors": editors,
        "videoMotion": {"available": video_ok, "detail": video_detail},
        "faceRetopo": {"available": face_ok, "detail": video_detail if face_ok else tr("缺少 solutions.face_mesh")},
        "providers": providers.list_providers(store, blender_available=editors["blender"]["available"]),
    }


@router.post("/production/editors/config")
async def configure_editor_endpoint(request: Request) -> dict[str, Any]:
    from .editors import save_editor_override

    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=422, detail=tr("编辑器配置必须为 JSON")) from None
    if not isinstance(body, dict) or not isinstance(body.get("editor"), str):
        raise HTTPException(status_code=422, detail=tr("请提供 editor 字段（blender / godot / unity / unreal）"))
    store = _get_store(request)
    try:
        editors = await run_in_threadpool(save_editor_override, store, body["editor"], body.get("path"))
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    return {"editors": editors}


@router.get("/production/editors/updates")
async def editor_updates_endpoint(request: Request) -> dict[str, Any]:
    """Installed vs latest vs supported range per editor. Cache only: never touches the network."""
    from .editor_updates import get_update_status

    return {"editors": await run_in_threadpool(get_update_status, _get_store(request))}


@router.post("/production/editors/updates/check")
async def check_editor_updates_endpoint(request: Request) -> dict[str, Any]:
    """Query the official sources (12h cache unless refresh=true). Offline never raises: status becomes 'unknown'."""
    from .editor_updates import get_update_status

    try:
        body = await request.json()
    except ValueError:
        body = {}
    body = body if isinstance(body, dict) else {}
    kinds = body.get("editors")
    kinds = [str(k) for k in kinds] if isinstance(kinds, list) else None
    editors = await run_in_threadpool(
        lambda: get_update_status(_get_store(request), check=True, force=body.get("refresh") is True, kinds=kinds)
    )
    return {"editors": editors}


@router.post("/production/editors/update")
async def start_editor_update_endpoint(request: Request) -> dict[str, Any]:
    """User-triggered update: managed install job (Blender, Godot) or open Unity Hub / Epic Games Launcher."""
    from .editor_updates import start_update

    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(status_code=422, detail=tr("更新请求必须为 JSON")) from None
    if not isinstance(body, dict) or not isinstance(body.get("editor"), str):
        raise HTTPException(status_code=422, detail=tr("请提供 editor 字段（blender / godot / unity / unreal）"))
    channel = body.get("channel") if isinstance(body.get("channel"), str) else "tested"
    try:
        return await run_in_threadpool(start_update, _get_store(request), body["editor"].strip().lower(), channel)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None


@router.get("/production/editors/update/jobs/{job_id}")
async def editor_update_job_endpoint(job_id: str) -> dict[str, Any]:
    from .editor_updates import get_job

    job = get_job(job_id) if JOB_ID_RE.match(job_id) else None
    if job is None:
        raise HTTPException(status_code=404, detail=tr("找不到该更新任务"))
    return {"job": job}


@router.post("/production/editors/update/jobs/{job_id}/cancel")
async def cancel_editor_update_job_endpoint(job_id: str) -> dict[str, Any]:
    from .editor_updates import cancel_job

    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail=tr("找不到该更新任务"))
    try:
        return {"job": cancel_job(job_id)}
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None


def inspect_model_asset(store: Any, asset_id: str) -> dict[str, Any]:
    tmp_dir = _make_stage_tempdir(store, "prod_inspect_")
    try:
        with _open_existing_asset(store, asset_id, tr("模型资产")) as source_path:
            out = _run_blender_script(
                "blender_refine.py",
                [str(source_path), str(tmp_dir / "unused.glb"), json.dumps({"op": "inspect"})],
                cwd=tmp_dir,
                error_prefix=tr("Blender 网格体检"),
            )
        parsed = _parse_astudio_result(out)
        if not parsed or not parsed.get("ok"):
            raise ProductionError(tr("网格体检未返回结构化结果"))
        return {"assetId": asset_id, "report": parsed}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.get("/production/status")
async def production_status(request: Request) -> dict[str, Any]:
    return await run_in_threadpool(get_production_status, _get_store(request))


@router.post("/production/inspect/{id}")
async def inspect_model_endpoint(id: str, request: Request) -> dict[str, Any]:
    store = _get_store(request)
    asset_id = _validate_asset_id(id, tr("模型资产"))
    _check_existing_asset(store, asset_id, tr("模型资产"))
    try:
        return await run_in_threadpool(inspect_model_asset, store, asset_id)
    except ProductionError as exc:
        raise HTTPException(status_code=502, detail=exc.user_message) from exc


class SfxGenerateRequest(BaseModel):
    prompt: str = ""
    soundClass: Optional[str] = None
    material: Optional[str] = None
    weight: Optional[str] = None
    source: Optional[Literal["recipe", "library"]] = None
    name: Optional[str] = None
    category: Literal["sfx", "ambient", "voice"] = "sfx"
    durationSec: float = 2.0


class SfxImportRequest(BaseModel):
    wavBase64: str
    name: Optional[str] = None
    category: Literal["sfx", "ambient", "voice"] = "sfx"


class UnifiedSceneSaveRequest(BaseModel):
    id: Optional[str] = None
    name: str
    description: Optional[str] = ""
    scene: dict[str, Any]


@router.get("/audio")
async def list_audio_endpoint(request: Request, project: str | None = None) -> dict[str, Any]:
    items = await run_in_threadpool(sfx_engine.list_audio, _get_store(request), project=project)
    return {"audio": items}


@router.post("/audio/generate")
async def generate_audio_endpoint(body: SfxGenerateRequest, request: Request) -> dict[str, Any]:
    try:
        clip = await run_in_threadpool(
            sfx_engine.generate_sfx,
            _get_store(request),
            prompt=body.prompt,
            name=body.name,
            category=body.category,
            duration_sec=body.durationSec,
            sound_class=body.soundClass,
            material=body.material,
            weight=body.weight,
            source=body.source,
        )
    except PlannerValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.user_message) from exc
    except PlannerUnavailableError as exc:
        raise HTTPException(status_code=503, detail=exc.user_message) from exc
    except PlannerTimeoutError as exc:
        raise HTTPException(status_code=504, detail=exc.user_message) from exc
    except PlannerError as exc:
        raise HTTPException(status_code=502, detail=exc.user_message) from exc
    return {"ok": True, "audio": clip}


@router.post("/audio/import")
async def import_audio_endpoint(body: SfxImportRequest, request: Request) -> dict[str, Any]:
    clip = await run_in_threadpool(
        sfx_engine.import_sfx,
        _get_store(request),
        wav_base64=body.wavBase64,
        name=body.name or tr("导入音效"),
        category=body.category,
    )
    return {"ok": True, "audio": clip}


@router.get("/audio/{audio_id}/file")
async def get_audio_file_endpoint(audio_id: str, request: Request):
    path = await run_in_threadpool(sfx_engine.audio_path, _get_store(request), audio_id)
    return FileResponse(path, media_type="audio/wav")


@router.get("/scenes")
async def list_scenes_endpoint(request: Request, project: str | None = None) -> dict[str, Any]:
    rows = await run_in_threadpool(scenes.list_scenes, _get_store(request), project=project)
    return {"scenes": rows}


@router.post("/scenes")
async def save_scene_endpoint(body: UnifiedSceneSaveRequest, request: Request) -> dict[str, Any]:
    saved = await run_in_threadpool(
        scenes.save_scene,
        _get_store(request),
        name=body.name,
        scene=body.scene,
        scene_id=body.id,
        description=body.description or "",
    )
    return {"ok": True, "scene": saved}


@router.get("/scenes/{scene_id}")
async def get_scene_endpoint(scene_id: str, request: Request) -> dict[str, Any]:
    row = await run_in_threadpool(scenes.get_scene, _get_store(request), scene_id)
    return {"ok": True, "scene": row}


@router.post("/scenes/{scene_id}/delete")
async def delete_scene_endpoint(scene_id: str, request: Request) -> dict[str, Any]:
    return await run_in_threadpool(scenes.delete_scene, _get_store(request), scene_id)



# ---------------------------------------------------------------------------
# Pillars 1-5: Curated IK Presets, FBX/BVH Import, Blending, Multi-Clip, Rig Linter & Assemblies
# ---------------------------------------------------------------------------
@router.get("/production/motion/presets")
def list_motion_presets_endpoint(refresh: bool = False) -> dict[str, Any]:
    from core_daemon import motion_library, preset_store
    if refresh:
        preset_store.invalidate_catalog()
    return {"presets": motion_library.list_motion_presets(), "store": preset_store.status()}


@router.get("/production/motion/presets/{preset_id}/preview")
async def preview_motion_preset_endpoint(
    preset_id: str,
    mannequin: str = Query(...),
    leftHandPose: Optional[str] = Query(default=None),
    rightHandPose: Optional[str] = Query(default=None),
    antiClip: bool = Query(default=True),
) -> Response:
    """Retarget a cloud motion preset onto the explicitly selected mannequin in memory for 3D viewport preview."""
    from core_daemon import motion_edit, motion_library, preset_store

    mannequin_path = find_mannequin_glb(mannequin)
    explicit_l = motion_edit.validate_hand_pose(leftHandPose, "leftHandPose") if leftHandPose is not None else None
    explicit_r = motion_edit.validate_hand_pose(rightHandPose, "rightHandPose") if rightHandPose is not None else None

    def _build() -> bytes:
        raw = preset_store.open_preview(f"motion.{preset_id}")
        rows = {p["id"]: p for p in motion_library.list_motion_presets()}
        meta = rows.get(preset_id) or {}
        defaults = meta.get("defaultHandPoses")
        l_pose = (
            explicit_l
            if leftHandPose is not None
            else (motion_edit.validate_hand_pose(defaults[0], "defaultHandPoses[0]") if isinstance(defaults, (list, tuple)) and len(defaults) == 2 else None)
        )
        r_pose = (
            explicit_r
            if rightHandPose is not None
            else (motion_edit.validate_hand_pose(defaults[1], "defaultHandPoses[1]") if isinstance(defaults, (list, tuple)) and len(defaults) == 2 else None)
        )
        return motion_edit.retarget_motion(
            motion_edit.GlbBytes(raw, preset_id),
            mannequin_path,
            align_rest_pose=True,
            ground_feet=True,
            loop_blend_frames=0,
            left_hand_pose=l_pose,
            right_hand_pose=r_pose,
            anti_clip=bool(antiClip),
            source_skeleton_standard=meta.get("skeletonStandard"),
            target_skeleton_standard="assetstudio_mannequin",
        )

    glb_bytes = await run_in_threadpool(_build)
    return Response(content=glb_bytes, media_type="model/gltf-binary", headers={"Cache-Control": "no-store"})


@router.post("/production/motion/preset")
async def generate_motion_preset_endpoint(body: MotionPresetGenerateRequest, request: Request) -> dict[str, str]:
    from core_daemon import motion_library, preset_store

    store = _get_store(request)
    manager = _get_manager(request)
    target_id = _validate_asset_id(body.targetModelId, tr("目标角色资产")) if body.targetModelId else None
    if target_id:
        _check_existing_asset(store, target_id, tr("目标角色资产"))
    # Fails here, with its code, when the account or this offline cache cannot provide the preset.
    await run_in_threadpool(preset_store.check, f"motion.{body.presetId}")

    def _run() -> dict[str, Any]:
        try:
            return motion_library.generate_preset_motion(store, body.presetId, target_model_id=target_id)["asset"]
        except Problem:
            raise
        except Exception as exc:
            raise ProductionError(tr("生成内置 IK 动作失败"), str(exc)) from exc

    return _submit_or_http(manager, "motion_preset", _run)


# ---------------------------------------------------------------------------
# Server-delivered presets (core_daemon/preset_store.py): state, download with progress, thumbnails, unlock
# ---------------------------------------------------------------------------
@router.get("/production/presets/status")
def preset_store_status() -> dict[str, Any]:
    from core_daemon import preset_store
    return {**preset_store.status(), "progress": preset_store.progress()}


@router.post("/production/presets/{asset_id}/download")
def preset_download(asset_id: str) -> dict[str, Any]:
    from core_daemon import preset_store
    return {"ok": True, "progress": preset_store.start_download(asset_id)}


@router.get("/production/presets/{asset_id}/thumbnail")
def preset_thumbnail(asset_id: str) -> Response:
    from core_daemon import preset_store
    data = preset_store.thumbnail(asset_id)
    if not data:
        raise HTTPException(status_code=404, detail=tr("没有缩略图"))
    media = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg" if data[:3] == b"\xff\xd8\xff" else "image/webp"
    return Response(content=data, media_type=media, headers={"Cache-Control": "max-age=3600"})


@router.post("/production/presets/{asset_id}/unlock")
def preset_unlock(asset_id: str, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    from core_daemon import preset_store
    expected = payload.get("expectedCredits") if isinstance(payload, dict) else None
    result = preset_store.unlock(asset_id, expected=int(expected) if expected is not None else None)
    return {"ok": True, **{k: v for k, v in result.items() if k != "licence"}}


@router.get("/production/vfx/volumes")
def vfx_volume_list() -> dict[str, Any]:
    """Every gas volume the workshop can draw, with whether this account can load it right now (state:
    available, login, offline, licence, locked). The two basic volumes are static files; the rest are
    delivered presets of the family vfx_volume."""
    from core_daemon import vfx_volume
    return {"volumes": vfx_volume.library()}


@router.get("/production/vfx/volumes/{name}/png")
def vfx_volume_png(name: str, preview: bool = False) -> Response:
    """The atlas PNG of a delivered volume, downloaded when needed and decrypted in memory (never written to disk),
    the way the retargeted motion preview is served. Fails with the preset store's codes unless `preview=True`."""
    from core_daemon import preset_store, vfx_volume
    entry = vfx_volume.manifest().get(name)
    if entry is not None and "asset" not in entry:
        raise Problem(404, tr("没有这个预设：{asset_id}", asset_id=f"{vfx_volume.FAMILY}.{name[:40]}"), code="PRESET_NOT_FOUND")
    asset = entry["asset"] if entry else f"{vfx_volume.FAMILY}.{name[:40]}"
    data = preset_store.open_preview(asset) if preview else preset_store.open(asset)
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get("/production/vfx/presets")
def vfx_preset_list(refresh: bool = False) -> dict[str, Any]:
    """The VFX library: the cloud catalogue of finished presets for this account, with what each one is now (state:
    ready, download, downloading, locked, offline, online_required, expired, or login when nobody is signed in).
    Public thumbnails come from /production/presets/{assetId}/thumbnail. Live 3D viewport preview is available through
    /production/vfx/presets/{preset_id}/preview (short-lived signed cloud links, previewOnly), while /design and
    export require a grant."""
    from core_daemon import preset_store, vfx_library
    if refresh:
        preset_store.invalidate_catalog()
    return {"presets": vfx_library.presets(), "store": preset_store.status()}


@router.get("/production/vfx/presets/{preset_id}/preview")
def vfx_preset_preview(preset_id: str) -> Response:
    """Live 3D viewport preview of a VFX preset without requiring login; marks `previewOnly` when unentitled so export
    and save remain strictly gated."""
    from core_daemon import vfx_library
    body = json.dumps(vfx_library.preview_design(preset_id), ensure_ascii=False, separators=(",", ":"))
    return Response(content=body, media_type="application/json", headers={"Cache-Control": "no-store"})


@router.get("/production/vfx/presets/{preset_id}/design")
def vfx_preset_design(preset_id: str) -> Response:
    """The design of a preset, fetched through the preset store and decrypted in memory (never written to disk as a
    preset): the answer is the scene data of a placed effect. Fails with the store's codes (AUTH_REQUIRED, NOT_ENTITLED,
    OFFLINE_NOT_CACHED, LICENCE_EXPIRED)."""
    from core_daemon import vfx_library
    body = json.dumps(vfx_library.design(preset_id), ensure_ascii=False, separators=(",", ":"))
    return Response(content=body, media_type="application/json", headers={"Cache-Control": "no-store"})


@router.post("/production/motion/import-mocap")
async def import_mocap_endpoint(
    request: Request,
    name: str = Query(default="mocap.fbx", min_length=1, max_length=160),
) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    ext = Path(name).suffix.lower() or ".fbx"
    if ext not in (".fbx", ".bvh", ".glb", ".gltf"):
        raise HTTPException(status_code=422, detail=tr("仅支持导入 .fbx / .bvh / .glb 动捕文件"))
    tmp_dir = _make_stage_tempdir(store, "prod_mocap_")
    src_path = tmp_dir / f"upload{ext}"
    try:
        total = 0
        with src_path.open("wb") as fh:
            async for chunk in request.stream():
                total += len(chunk)
                if total > 128 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail=tr("动捕文件超过 128 MiB"))
                fh.write(chunk)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    def _run() -> dict[str, Any]:
        from core_daemon import motion_library
        try:
            return motion_library.import_mocap_file(store, src_path, name=name)["asset"]
        except Exception as exc:
            raise ProductionError(tr("外部动捕导入失败"), str(exc)) from exc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "motion_import_mocap", _run)


@router.post("/production/motion/blend")
async def blend_motion_endpoint(body: MotionBlendRequest, request: Request) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    base_id = _validate_asset_id(body.baseAssetId, tr("基础动作"))
    ov_id = _validate_asset_id(body.overlayAssetId, tr("叠加动作"))
    _check_existing_asset(store, base_id, tr("基础动作"))
    _check_existing_asset(store, ov_id, tr("叠加动作"))

    def _run() -> dict[str, Any]:
        from core_daemon import motion_library
        try:
            return motion_library.blend_motion_layers(
                store, base_id, ov_id, mask=body.mask, weight=body.weight, name=body.name, clip_index=body.clipIndex
            )["asset"]
        except Problem:
            raise
        except Exception as exc:
            raise ProductionError(tr("分层动作融合失败"), str(exc)) from exc

    return _submit_or_http(manager, "motion_blend", _run)


@router.post("/production/motion/pack-clips")
async def pack_clips_endpoint(body: MotionPackClipsRequest, request: Request) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    rig_id = _validate_asset_id(body.rigAssetId, tr("角色绑定资产"))
    _check_existing_asset(store, rig_id, tr("角色绑定资产"))

    def _run() -> dict[str, Any]:
        from core_daemon import motion_library
        try:
            return motion_library.pack_clips_into_glb(store, rig_id, body.clips, name=body.name)["asset"]
        except Problem:
            raise
        except Exception as exc:
            raise ProductionError(tr("多 Clip 打包失败"), str(exc)) from exc

    return _submit_or_http(manager, "motion_pack_clips", _run)


@router.post("/production/rig/diagnose/{id}")
async def diagnose_rig_endpoint(
    id: str,
    request: Request,
    mannequin: Optional[Literal["female", "male"]] = Query(default=None),
) -> dict[str, Any]:
    store = _get_store(request)
    asset_id = _validate_asset_id(id, tr("角色资产"))
    _check_existing_asset(store, asset_id, tr("角色资产"))
    from core_daemon import rig_linter
    try:
        return await asyncio.to_thread(rig_linter.diagnose_asset, store, asset_id, mannequin=mannequin)
    except Problem:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=tr("骨架蒙皮体检失败: {exc}", exc=exc)) from exc


@router.post("/production/rig/repair/{id}")
async def repair_rig_endpoint(id: str, request: Request) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    asset_id = _validate_asset_id(id, tr("角色资产"))
    _check_existing_asset(store, asset_id, tr("角色资产"))

    def _run() -> dict[str, Any]:
        from core_daemon import rig_linter
        try:
            return rig_linter.repair_asset(store, asset_id)["asset"]
        except Problem:
            raise
        except Exception as exc:
            raise ProductionError(tr("骨架蒙皮自动修复失败"), str(exc)) from exc

    return _submit_or_http(manager, "rig_repair", _run)


@router.get("/production/assemblies")
async def list_assemblies_endpoint(request: Request, project: str | None = None) -> dict[str, Any]:
    from core_daemon import assemblies
    rows = await run_in_threadpool(assemblies.list_assemblies, _get_store(request), project=project)
    return {"assemblies": rows}


@router.post("/production/assemblies")
async def save_assembly_endpoint(body: CharacterAssemblySaveRequest, request: Request) -> dict[str, Any]:
    from core_daemon import assemblies
    saved = await run_in_threadpool(
        assemblies.save_assembly,
        _get_store(request),
        name=body.name,
        rig_asset_id=body.rigAssetId,
        clips=body.clips,
        weapons=body.weapons,
        tags=body.tags,
        notes=body.notes,
        assembly_id=body.id,
    )
    return {"ok": True, "assembly": saved}


@router.post("/production/assemblies/{assembly_id}/delete")
async def delete_assembly_endpoint(assembly_id: str, request: Request) -> dict[str, Any]:
    from core_daemon import assemblies
    return await run_in_threadpool(assemblies.delete_assembly, _get_store(request), assembly_id)


@router.post("/production/assemblies/{assembly_id}/bake")
async def bake_assembly_endpoint(assembly_id: str, request: Request) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)

    def _run() -> dict[str, Any]:
        from core_daemon import assemblies
        try:
            return assemblies.bake_assembly(store, assembly_id)["asset"]
        except Problem:
            raise
        except Exception as exc:
            raise ProductionError(tr("角色装配包烘焙失败"), str(exc)) from exc

    return _submit_or_http(manager, "assembly_bake", _run)


# ---------------------------------------------------------------------------
# Phase 2 & 3: Commercial Motion Studio (AI Engines, Stylize, Sequence, Export)
# ---------------------------------------------------------------------------
@router.get("/production/motion/ai-engines")
async def get_motion_ai_engines_endpoint(request: Request) -> dict[str, Any]:
    from core_daemon import motion_ai
    return await run_in_threadpool(motion_ai.get_ai_engine_status, _get_store(request))


@router.post("/production/motion/stylize/{motionId}")
async def stylize_motion_endpoint(
    motionId: str,
    body: MotionStylizeRequest,
    request: Request,
) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    asset_id = _validate_asset_id(motionId, tr("动作资产"))
    _check_existing_asset(store, asset_id, tr("动作资产"))
    try:
        speed = validate_finite_float(body.speed, 0.25, 3.0, "speed")
        amplitude = validate_finite_float(body.amplitude, 0.3, 1.8, "amplitude")
        arm_space = validate_finite_float(body.armSpace, -0.5, 1.0, "armSpace")
        posture = validate_finite_float(body.posture, -0.5, 0.5, "posture")
    except PlannerValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.user_message) from exc

    def _run() -> dict[str, Any]:
        from core_daemon import motion_edit
        source_meta = store.asset(asset_id)
        tmp_dir = _make_stage_tempdir(store, "prod_motion_stylize_")
        try:
            with _open_existing_asset(store, asset_id, tr("动作资产")) as source_path:
                try:
                    glb_bytes = motion_edit.stylize_motion(
                        source_path,
                        speed=speed,
                        amplitude=amplitude,
                        arm_space=arm_space,
                        posture=posture,
                        root_motion_mode=body.rootMotionMode,
                        clip_index=body.clipIndex,
                        store=store,
                        asset_id=asset_id,
                    )
                except Problem:
                    raise
                except Exception as exc:
                    raise ProductionError(tr("动作风格化与根运动解算失败"), str(exc)) from exc
            out_glb = _write_glb_result(glb_bytes, tmp_dir / "stylized.glb", tr("动作风格化"))
            base_stem = _clean_motion_base_stem(source_meta.get("name"), "stylized_motion")
            out_name = f"{base_stem}.glb" if body.replaceSource else f"{base_stem}_stylized.glb"
            rec = store.import_path(
                out_glb,
                source="motion",
                parent_id=asset_id,
                category=source_meta.get("category"),
                tags=source_meta.get("tags") or None,
                operation={
                    "kind": "motion_stylize",
                    "parentId": asset_id,
                    "clipIndex": body.clipIndex,
                    "speed": speed,
                    "amplitude": amplitude,
                    "armSpace": arm_space,
                    "posture": posture,
                    "rootMotionMode": body.rootMotionMode,
                    "replaceSource": bool(body.replaceSource),
                },
                name=out_name,
                skeleton_standard=source_meta.get("skeletonStandard"),
                motion_category=source_meta.get("motionCategory"),
            )
            motion_doc.copy_rig_profile(store, asset_id, rec["id"])
            _replace_source_if_requested(store, asset_id, rec, bool(body.replaceSource))
            return rec
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "motion_stylize", _run)


@router.post("/production/motion/sequence")
async def sequence_motion_endpoint(body: MotionSequenceRequest, request: Request) -> dict[str, str]:
    store = _get_store(request)
    manager = _get_manager(request)
    if not body.clips:
        raise HTTPException(status_code=400, detail=tr("串联片段列表不能为空"))
    if len(body.clips) > 24:
        raise HTTPException(status_code=400, detail=tr("单次串联片段数量不能超过 24 个"))

    validated_clips: list[tuple[str, int, float, int]] = []
    for idx, item in enumerate(body.clips):
        aid = _validate_asset_id(item.assetId, tr("第 {index} 个动作资产", index=idx + 1))
        _check_existing_asset(store, aid, tr("第 {index} 个动作资产", index=idx + 1))
        try:
            spd = validate_finite_float(item.speed, 0.25, 3.0, "speed")
            bf = validate_finite_int(item.blendFrames, 0, 90, "blendFrames")
        except PlannerValidationError as exc:
            raise HTTPException(status_code=400, detail=exc.user_message) from exc
        validated_clips.append((aid, int(item.clipIndex), spd, bf))

    try:
        loop_bf = validate_finite_int(body.loopBlendFrames, 0, 90, "loopBlendFrames")
    except PlannerValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.user_message) from exc

    clip_name = sanitize_name(body.name or "Sequenced_Motion", "Sequenced_Motion", max_len=56)

    def _run() -> dict[str, Any]:
        from core_daemon import motion_edit
        tmp_dir = _make_stage_tempdir(store, "prod_motion_seq_")
        try:
            with ExitStack() as stack:
                seq_items: list[tuple[Path, int, float, int]] = []
                rig_specs: list[dict[str, Any]] = []
                for aid, cidx, spd, bf in validated_clips:
                    seq_items.append((stack.enter_context(_open_existing_asset(store, aid, tr("动作资产"))), cidx, spd, bf))
                    rig_specs.append({"store": store, "asset_id": aid})
                try:
                    glb_bytes = motion_edit.sequence_motions(
                        seq_items,
                        loop_blend_frames=loop_bf,
                        name=clip_name,
                        rig_specs=rig_specs,
                    )
                except Problem:
                    raise
                except Exception as exc:
                    raise ProductionError(tr("多段动作无缝串联失败"), str(exc)) from exc
            out_glb = _write_glb_result(glb_bytes, tmp_dir / "sequenced.glb", tr("多段动作串联"))
            origins = store.combined_origin_presets(*(a for a, _, _, _ in validated_clips))
            rec = store.import_path(
                out_glb,
                source="motion",
                parent_id=validated_clips[0][0],
                category="motion_clip",
                tags=["多段串联", "30FPS"],
                operation={
                    "kind": "motion_sequence",
                    "mode": glb_bytes.mode,
                    "fingersDropped": glb_bytes.fingers_dropped,
                    "clips": [
                        {"assetId": a, "clipIndex": ci, "speed": sp, "blendFrames": bf}
                        for a, ci, sp, bf in validated_clips
                    ],
                    "loopBlendFrames": loop_bf,
                },
                name=f"{clip_name}.glb",
                origin_presets=origins or None,
                skeleton_standard=glb_bytes.skeleton_standard,
            )
            if glb_bytes.mode == "lossless":
                motion_doc.copy_rig_profile(store, validated_clips[0][0], rec["id"])
            return {**rec, "mode": glb_bytes.mode, "fingersDropped": glb_bytes.fingers_dropped}
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return _submit_or_http(manager, "motion_sequence", _run)


@router.post("/production/motion/export")
async def export_motion_endpoint(body: MotionExportRequest, request: Request) -> dict[str, Any]:
    from core_daemon import motion_export

    store = _get_store(request)
    raw_ids: list[str] = []
    if body.motionIds:
        raw_ids.extend(body.motionIds)
    elif body.motionId:
        raw_ids.append(body.motionId)
    if not raw_ids:
        raise HTTPException(status_code=400, detail=tr("请至少提供一个要导出的 motionId 或 motionIds"))
    if len(raw_ids) > 32:
        raise HTTPException(status_code=400, detail=tr("单次批量导出动作数量不能超过 32 个"))

    clean_ids: list[str] = []
    for raw_id in raw_ids:
        cid = _validate_asset_id(raw_id, tr("动作资产"))
        _check_existing_asset(store, cid, tr("动作资产"))
        clean_ids.append(cid)

    model_id = _validate_asset_id(body.modelId, tr("目标模型资产")) if body.modelId else None
    if model_id:
        _check_existing_asset(store, model_id, tr("目标模型资产"))

    try:
        fps_val = validate_finite_int(body.fps, 15, 120, "fps")
    except PlannerValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.user_message) from exc

    try:
        return await run_in_threadpool(
            motion_export.export_motion_package,
            store,
            motion_ids=clean_ids,
            fmt=body.format,
            skeleton_standard=body.skeletonStandard,
            fps=fps_val,
            root_motion_mode=body.rootMotionMode,
            only_animation=bool(body.onlyAnimation),
            model_id=model_id,
            name=body.name,
            expected_credits=body.expectedCredits,
        )
    except ProductionError as exc:
        raise HTTPException(status_code=502, detail=exc.user_message) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/production/motion/export-file/{token}/{filename}")
def download_exported_motion_file(token: str, filename: str, request: Request) -> FileResponse:
    from core_daemon import motion_export

    store = _get_store(request)
    try:
        path = motion_export.resolve_export_file(store, token, filename)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    ext = path.suffix.lower()
    if ext == ".glb":
        media_type = "model/gltf-binary"
    elif ext == ".bvh":
        media_type = "text/plain; charset=utf-8"
    else:
        media_type = "application/octet-stream"
    return FileResponse(
        path,
        media_type=media_type,
        filename=path.name,
        headers={"Cache-Control": "no-store"},
    )


# ---------------------------------------------------------------------------
# BYOK API Key Hub, Built-in Studio Agent, Commercialization & Procedural Models
# ---------------------------------------------------------------------------


class AiKeyConfigRequest(BaseModel):
    providerId: str
    apiKey: Optional[str] = None
    clearKey: bool = False
    baseUrl: Optional[str] = None
    model: Optional[str] = None
    enabled: Optional[bool] = None
    setActive: bool = False
    name: Optional[str] = None
    capability: Optional[str] = None
    protocol: Optional[str] = None
    cachedModels: Optional[list[str]] = None


class AiKeyTestRequest(BaseModel):
    providerId: str
    apiKey: Optional[str] = None
    baseUrl: Optional[str] = None
    protocol: Optional[str] = None


class AiKeyModelsRequest(BaseModel):
    providerId: Optional[str] = None
    apiKey: Optional[str] = None
    baseUrl: Optional[str] = None
    protocol: Optional[str] = None


class StudioAgentChatRequest(BaseModel):
    message: str
    history: list[dict[str, Any]] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)
    providerId: Optional[str] = None
    sessionId: Optional[str] = Field(default=None, max_length=80)


class GenerateSheetRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=400)
    source: Optional[Literal["byok"]] = None
    size: str = Field(default="1024x1024", max_length=32)


class AssetExportRequest(BaseModel):
    format: Literal["glb", "gltf", "obj", "blend", "fbx", "usd"] = "glb"
    engine: Literal["generic", "unity", "unreal", "godot"] = "generic"
    category: str = "medium_prop"
    platform: Literal["pc", "mobile"] = "pc"
    expectedCredits: Optional[int] = Field(default=None, ge=0, le=10_000_000)


class AssetBatchExportRequest(BaseModel):
    assetIds: list[str] = Field(min_length=1, max_length=64)
    format: Literal["glb", "gltf", "obj", "blend", "fbx", "usd"] = "glb"
    engine: Literal["generic", "unity", "unreal", "godot"] = "generic"
    expectedCredits: Optional[int] = Field(default=None, ge=0, le=10_000_000)


class ProceduralModelGenerateRequest(BaseModel):
    params: Optional[dict[str, Any]] = None
    name: Optional[str] = None


@router.get("/production/ai/keys")
async def list_ai_keys_endpoint(request: Request) -> dict[str, Any]:
    from . import ai_keys

    return await run_in_threadpool(ai_keys.list_ai_providers, _get_store(request))


@router.post("/production/ai/keys")
async def configure_ai_key_endpoint(body: AiKeyConfigRequest, request: Request) -> dict[str, Any]:
    from . import ai_keys

    try:
        return await run_in_threadpool(
            ai_keys.configure_ai_provider,
            _get_store(request),
            body.providerId,
            api_key=body.apiKey,
            clear_key=body.clearKey,
            base_url=body.baseUrl,
            model=body.model,
            enabled=body.enabled,
            set_active=body.setActive,
            name=body.name,
            capability=body.capability,
            protocol=body.protocol,
            cached_models=body.cachedModels,
        )
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.delete("/production/ai/keys/{provider_id}")
async def delete_ai_key_endpoint(provider_id: str, request: Request) -> dict[str, Any]:
    from . import ai_keys

    try:
        return await run_in_threadpool(ai_keys.delete_ai_provider, _get_store(request), provider_id)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.post("/production/ai/keys/models")
async def fetch_ai_key_models_endpoint(body: AiKeyModelsRequest, request: Request) -> dict[str, Any]:
    from . import ai_keys

    try:
        return await run_in_threadpool(
            ai_keys.fetch_provider_models,
            _get_store(request),
            body.providerId,
            api_key=body.apiKey,
            base_url=body.baseUrl,
            protocol=body.protocol,
        )
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.post("/production/ai/keys/test")
async def test_ai_key_endpoint(body: AiKeyTestRequest, request: Request) -> dict[str, Any]:
    from . import ai_keys

    try:
        return await run_in_threadpool(
            ai_keys.test_ai_provider,
            _get_store(request),
            body.providerId,
            api_key=body.apiKey,
            base_url=body.baseUrl,
            protocol=body.protocol,
        )
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.post("/production/ai/agent/chat")
async def studio_agent_chat_endpoint(body: StudioAgentChatRequest, request: Request) -> dict[str, Any]:
    from . import studio_agent
    from .api import _extract_port_from_host

    req_port = request.url.port or _extract_port_from_host(request.headers.get("host") or "")
    try:
        return await run_in_threadpool(
            studio_agent.run_studio_agent,
            _get_store(request),
            message=body.message,
            history=body.history,
            context=body.context,
            provider_id=body.providerId,
            mcp_port=req_port,
            session_id=body.sessionId,
        )
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.post("/production/ai/agent/turn")
async def studio_agent_turn_start_endpoint(body: StudioAgentChatRequest, request: Request) -> dict[str, Any]:
    from . import studio_agent
    from .api import _extract_port_from_host

    req_port = request.url.port or _extract_port_from_host(request.headers.get("host") or "")
    try:
        turn = await run_in_threadpool(
            studio_agent.start_studio_agent_turn,
            _get_store(request),
            message=body.message,
            history=body.history,
            context=body.context,
            provider_id=body.providerId,
            mcp_port=req_port,
            session_id=body.sessionId,
        )
        return {"ok": True, "turn": turn}
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


class WorkshopAgentTurnRequest(BaseModel):
    scope: Literal["motion", "vfx", "sfx", "ui", "scene"]
    prompt: str = Field(default="", max_length=4000)
    context: dict[str, Any] = Field(default_factory=dict)
    cli: str | None = Field(default=None, max_length=32)


_MAX_AGENT_ATTACHMENT_BYTES = 50 * 1024 * 1024
_IMAGE_ATT_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg", ".tga", ".tif", ".tiff", ".exr", ".hdr"}
_MODEL_ATT_EXTS = {".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply", ".usd", ".usda", ".usdc", ".usdz", ".dae", ".blend", ".bvh"}
_AUDIO_ATT_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".aiff"}
_VIDEO_ATT_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
_TEXT_ATT_EXTS = {".txt", ".md", ".json", ".yaml", ".yml", ".xml", ".csv", ".py", ".ts", ".tsx", ".js", ".cs", ".gd", ".glsl", ".wgsl", ".hlsl", ".html", ".css"}


def _attachment_target(store, name: str) -> tuple[Path, str, str]:
    """A fresh file in the shared attachment folder for a file called `name`: (path, display name, extension)."""
    import uuid as _uuid

    att_dir = store.exports / "agent_attachments"
    att_dir.mkdir(parents=True, exist_ok=True)
    raw_name = Path(name).name.strip() or "attachment"
    ext = Path(raw_name).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff._-]+", "_", Path(raw_name).stem).strip("._-") or "file"
    return att_dir / f"{_uuid.uuid4().hex[:12]}_{stem[:80]}{ext[:16]}", raw_name, ext


def _attachment_record(dest: Path, raw_name: str, ext: str, size: int, mime: str) -> dict[str, Any]:
    if ext in _IMAGE_ATT_EXTS or mime.startswith("image/"):
        kind = "image"
    elif ext in _MODEL_ATT_EXTS:
        kind = "model"
    elif ext in _AUDIO_ATT_EXTS or mime.startswith("audio/"):
        kind = "audio"
    elif ext in _VIDEO_ATT_EXTS or mime.startswith("video/"):
        kind = "video"
    elif ext in _TEXT_ATT_EXTS or mime.startswith("text/"):
        kind = "text"
    else:
        kind = "file"
    return {
        "id": dest.name.split("_", 1)[0],
        "name": raw_name[:160],
        "path": str(dest.resolve()),
        "size": size,
        "mime": mime,
        "kind": kind,
    }


def stage_attachment(store, source: Path) -> dict[str, Any]:
    """Copy a local file into the attachment folder, as dropping it onto a workshop's input box does."""
    import mimetypes

    try:
        size = source.stat().st_size
    except OSError:
        raise Problem(422, tr("找不到附件：{path}", path=str(source))) from None
    if not source.is_file():
        raise Problem(422, tr("找不到附件：{path}", path=str(source)))
    if size > _MAX_AGENT_ATTACHMENT_BYTES:
        raise Problem(413, tr("附件超过 50 MiB 限制"))
    dest, raw_name, ext = _attachment_target(store, source.name)
    shutil.copyfile(source, dest)
    mime = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
    return _attachment_record(dest, raw_name, ext, size, mime)


@router.post("/production/agent-attachments")
async def upload_agent_attachment_endpoint(
    request: Request,
    name: str = Query(min_length=1, max_length=200),
) -> dict[str, Any]:
    """Stage any pasted or dropped file on local disk so local Agent CLIs can inspect or import it."""
    store = _get_store(request)
    dest, raw_name, ext = _attachment_target(store, name)
    count = 0
    try:
        with dest.open("wb") as fh:
            async for chunk in request.stream():
                count += len(chunk)
                if count > _MAX_AGENT_ATTACHMENT_BYTES:
                    raise HTTPException(status_code=413, detail=tr("附件超过 50 MiB 限制"))
                fh.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    mime = (request.headers.get("content-type") or "").split(";")[0].strip() or "application/octet-stream"
    return {"ok": True, "attachment": _attachment_record(dest, raw_name, ext, count, mime)}


@router.post("/production/agent-cli/turn")
async def agent_cli_workshop_turn_start_endpoint(body: WorkshopAgentTurnRequest, request: Request) -> dict[str, Any]:
    """Single unified entry point for all scoped workshop Agent turns (motion / vfx / sfx / ui / scene)."""
    from . import agent_cli
    from .api import _extract_port_from_host

    store = _get_store(request)
    req_port = request.url.port or _extract_port_from_host(request.headers.get("host") or "")
    try:
        turn = await run_in_threadpool(
            agent_cli.start_workshop_turn,
            store,
            scope=body.scope,
            prompt=body.prompt,
            context=body.context,
            mcp_port=req_port,
            cli=body.cli,
        )
        return {"ok": True, "turn": turn}
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.get("/production/agent-cli/turns")
async def agent_cli_turn_list_endpoint(request: Request, scope: str | None = None, limit: int = 50) -> dict[str, Any]:
    from . import agent_cli

    turns = await run_in_threadpool(agent_cli.list_live_turns, _get_store(request), scope=scope, limit=limit)
    return {"ok": True, "turns": turns}


@router.delete("/production/agent-cli/turns")
async def agent_cli_turn_clear_completed_endpoint(request: Request) -> dict[str, Any]:
    from . import agent_cli

    removed = await run_in_threadpool(agent_cli.clear_completed_turns, _get_store(request))
    return {"ok": True, "removed": removed}


@router.get("/production/agent-cli/turns/{turn_id}")
async def agent_cli_turn_get_endpoint(turn_id: str, request: Request) -> dict[str, Any]:
    from . import agent_cli

    turn = await run_in_threadpool(agent_cli.get_live_turn, turn_id, store=_get_store(request))
    if turn is None:
        raise HTTPException(status_code=404, detail=tr("未找到该 Agent 会话记录"))
    return {"ok": True, "turn": turn}


@router.post("/production/agent-cli/turns/{turn_id}/retry")
async def agent_cli_turn_retry_endpoint(turn_id: str, request: Request) -> dict[str, Any]:
    from . import agent_cli, agent_model_jobs, studio_agent
    from .api import _extract_port_from_host

    store = _get_store(request)
    req_port = request.url.port or _extract_port_from_host(request.headers.get("host") or "")
    try:
        turn, raw_ctx, cancel_ev = await run_in_threadpool(agent_cli.reopen_live_turn_for_retry, store, turn_id)
        kind = str((raw_ctx.get("retrySpec") or {}).get("kind") or "")
        if kind == "model_3d" or raw_ctx.get("scope") == "model_3d":
            agent_model_jobs.retry_refine_turn(
                store,
                turn_id=turn_id,
                raw_ctx=raw_ctx,
                cancel_ev=cancel_ev,
                mcp_port=req_port,
            )
        elif kind == "workshop" or raw_ctx.get("scope") in agent_cli.WORKSHOP_TURN_SCOPES:
            agent_cli.retry_workshop_turn(
                store,
                turn_id=turn_id,
                raw_ctx=raw_ctx,
                cancel_ev=cancel_ev,
                mcp_port=req_port,
            )
        else:
            studio_agent.retry_studio_agent_turn(
                store,
                turn_id=turn_id,
                raw_ctx=raw_ctx,
                cancel_ev=cancel_ev,
                mcp_port=req_port,
            )
        return {"ok": True, "turn": turn}
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.delete("/production/agent-cli/turns/{turn_id}")
async def agent_cli_turn_cancel_endpoint(turn_id: str, request: Request) -> dict[str, Any]:
    from . import agent_cli

    turn = await run_in_threadpool(agent_cli.cancel_live_turn, turn_id, store=_get_store(request))
    if turn is None:
        raise HTTPException(status_code=404, detail=tr("未找到该 Agent 会话记录"))
    return {"ok": True, "turn": turn}


@router.delete("/production/agent-cli/turns/{turn_id}/record")
async def agent_cli_turn_delete_endpoint(turn_id: str, request: Request) -> dict[str, Any]:
    from . import agent_cli

    try:
        removed = await run_in_threadpool(agent_cli.delete_live_turn_record, _get_store(request), turn_id)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return {"ok": True, "removed": removed}


@router.delete("/production/ai/agent/session/{session_id}")
async def reset_studio_agent_session_endpoint(session_id: str) -> dict[str, Any]:
    from . import agent_cli

    cleared = await run_in_threadpool(agent_cli.reset_session, session_id)
    return {"ok": True, "cleared": cleared}


@router.get("/production/commercial/status")
async def commercial_status_endpoint(request: Request) -> dict[str, Any]:
    from . import commercial

    return await run_in_threadpool(commercial.get_commercial_status, _get_store(request))


@router.get("/production/commercial/metrics")
async def commercial_metrics_get_endpoint(request: Request) -> dict[str, Any]:
    from . import commercial

    return await run_in_threadpool(commercial.get_catalog_metrics, _get_store(request))


@router.get("/production/models/presets")
async def list_model_presets_endpoint(refresh: bool = False) -> dict[str, Any]:
    from . import model_library, preset_store

    if refresh:
        preset_store.invalidate_catalog()
    presets = await run_in_threadpool(model_library.list_model_presets)
    return {"presets": presets, "store": await run_in_threadpool(preset_store.status)}


@router.get("/production/models/presets/{preset_id}/preview")
async def preview_model_preset_endpoint(preset_id: str) -> Response:
    """Stream a cloud/bundled model preset GLB in memory for live 3D viewport preview without login."""
    from . import preset_store

    glb_bytes = await run_in_threadpool(preset_store.open_preview, f"model.{preset_id}")
    return Response(content=glb_bytes, media_type="model/gltf-binary", headers={"Cache-Control": "no-store"})


@router.post("/production/models/presets/{preset_id}/generate")
async def generate_model_preset_endpoint(
    preset_id: str,
    body: ProceduralModelGenerateRequest,
    request: Request,
) -> dict[str, Any]:
    from . import model_library

    try:
        return await run_in_threadpool(
            model_library.generate_builtin_model,
            _get_store(request),
            preset_id,
            params=body.params,
            name=body.name,
        )
    except Problem:
        raise  # keeps the preset code (AUTH_REQUIRED, NOT_ENTITLED, OFFLINE_NOT_CACHED, ...)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=tr("PBR 模型变体生成失败：{exc}", exc=exc)) from exc


@router.post("/production/models/assets/{asset_id}/variant")
async def generate_asset_variant_endpoint(
    asset_id: str,
    body: ProceduralModelGenerateRequest,
    request: Request,
) -> dict[str, Any]:
    from . import model_library

    store = _get_store(request)
    cid = _validate_asset_id(asset_id, tr("模型资产"))
    _check_existing_asset(store, cid, tr("模型资产"))
    try:
        return await run_in_threadpool(
            model_library.generate_asset_variant,
            store,
            cid,
            params=body.params,
            name=body.name,
        )
    except Problem:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=tr("PBR 变体生成失败：{exc}", exc=exc)) from exc


class Reference3DImageRequest(BaseModel):
    imageBase64: str = Field(min_length=64)
    name: str = Field(default="", max_length=60)
    # The object's real longest dimension in metres; omitted keeps the generated model's own size.
    targetLength: float | None = Field(default=None, gt=0.05, le=500.0)


class Reference3DStartRequest(Reference3DImageRequest):
    # "auto" remains a local-only alias. Paid routes require an explicit provider.
    method: Literal["local", "auto", "tripo_web", "tripo"] = "local"
    textureQuality: Literal["standard", "detailed"] = "standard"


class Reference3DApprovalRequest(BaseModel):
    replacements: dict[Literal["front", "right", "top", "back", "left", "bottom"], str] = Field(default_factory=dict)


@router.post("/production/reference3d/concept")
async def reference3d_concept_endpoint(body: Reference3DImageRequest, request: Request) -> dict[str, Any]:
    from . import reference_jobs

    try:
        job = await run_in_threadpool(reference_jobs.start_concept_upload, _get_store(request),
                                      image_base64=body.imageBase64, name=body.name, target_length=body.targetLength)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return {"ok": True, "job": reference_jobs.public_job(job)}


@router.post("/production/reference3d/jobs/{job_id}/approve")
async def reference3d_approve_endpoint(job_id: str, body: Reference3DApprovalRequest, request: Request) -> dict[str, Any]:
    from . import reference_jobs

    try:
        job = await run_in_threadpool(reference_jobs.approve_concept_upload, _get_store(request), job_id,
                                      body.replacements)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return {"ok": True, "job": reference_jobs.public_job(job)}


@router.get("/production/reference3d/capabilities")
async def reference3d_capabilities_endpoint(request: Request) -> dict[str, Any]:
    from . import reference_jobs

    return {"ok": True, **(await run_in_threadpool(reference_jobs.capabilities, _get_store(request)))}


@router.post("/production/reference3d/start")
async def reference3d_start_endpoint(body: Reference3DStartRequest, request: Request) -> dict[str, Any]:
    from . import reference_jobs

    try:
        job = await run_in_threadpool(
            reference_jobs.start_job,
            _get_store(request),
            image_base64=body.imageBase64,
            name=body.name,
            target_length=body.targetLength,
            method=body.method,
            texture_quality=body.textureQuality,
        )
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return {"ok": True, "job": reference_jobs.public_job(job)}


@router.get("/production/reference3d/jobs")
async def reference3d_list_endpoint(request: Request, project: str | None = None) -> dict[str, Any]:
    from . import reference_jobs

    jobs = await run_in_threadpool(reference_jobs.list_jobs, _get_store(request), project=project)
    return {"jobs": [reference_jobs.public_job(j) for j in jobs]}


@router.get("/production/reference3d/jobs/{job_id}")
async def reference3d_get_endpoint(job_id: str, request: Request) -> dict[str, Any]:
    from . import reference_jobs

    try:
        job = await run_in_threadpool(reference_jobs.get_job, _get_store(request), job_id)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return {"job": reference_jobs.public_job(job)}


@router.delete("/production/reference3d/jobs/{job_id}")
async def reference3d_delete_endpoint(job_id: str, request: Request) -> dict[str, Any]:
    from . import reference_jobs

    try:
        return await run_in_threadpool(reference_jobs.delete_job, _get_store(request), job_id)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.get("/production/reference3d/media/{job_id}/{filename}")
def reference3d_media_endpoint(job_id: str, filename: str, request: Request):
    from . import reference_jobs

    try:
        path = reference_jobs.get_media_path(_get_store(request), job_id, filename)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    media_type = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else ("image/webp" if path.suffix.lower() == ".webp" else "image/png")
    return FileResponse(path, media_type=media_type)


# ---------------------------------------------------------------------------
# Agent-driven 3D Modeling Jobs & Local CLI Launcher (M4)
# ---------------------------------------------------------------------------

class AgentModelStartRequest(BaseModel):
    componentWorkflow: bool = False
    singleQuality: Literal["quick", "balanced", "premium"] | None = None
    imageBase64: str | None = Field(default=None, max_length=35_000_000)
    prompt: str = Field(default="", max_length=1200)
    name: str | None = Field(default=None, max_length=80)
    cli: str | None = Field(default=None, max_length=24)
    budget: dict[str, Any] | None = None
    parallelMode: Literal["auto", "parallel", "off"] | None = None
    parallelConcurrency: int | None = Field(default=None, ge=1, le=8)


class AgentCliSettingsRequest(BaseModel):
    preferredCli: str | None = Field(default=None, max_length=32)
    timeoutMinutes: int | None = Field(default=None, ge=1, le=240)
    customCliName: str | None = Field(default=None, max_length=48)
    customCliCommand: str | None = Field(default=None, max_length=260)
    customCliArgs: str | None = Field(default=None, max_length=600)
    allowUnrestricted: dict[str, bool] | None = None
    componentParallelMode: Literal["auto", "off"] | None = None
    componentParallelConcurrency: int | None = Field(default=None, ge=1, le=8)


class AgentModelRefineRequest(BaseModel):
    assetId: str | None = Field(default=None, max_length=128)
    instruction: str = Field(default="", max_length=1200)
    parts: list[str] = Field(default_factory=list)
    snips: list[dict[str, Any]] = Field(default_factory=list)
    referenceImageBase64: str | None = Field(default=None, max_length=35_000_000)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    jobId: str | None = Field(default=None, max_length=64)
    cli: str | None = Field(default=None, max_length=32)
    budget: dict[str, Any] | None = None


@router.post("/production/agent-model/refine")
async def agent_model_refine_endpoint(body: AgentModelRefineRequest, request: Request) -> dict[str, Any]:
    from . import agent_model_jobs
    from .api import _extract_port_from_host

    req_port = request.url.port or _extract_port_from_host(request.headers.get("host") or "")
    try:
        return await run_in_threadpool(
            agent_model_jobs.refine_model_with_cli,
            _get_store(request),
            asset_id=body.assetId,
            instruction=body.instruction,
            parts=body.parts,
            snips=body.snips,
            reference_image_base64=body.referenceImageBase64,
            attachments=body.attachments,
            job_id=body.jobId,
            mcp_port=req_port,
            cli=body.cli,
            budget=body.budget,
        )
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.post("/production/agent-model/turn")
async def agent_model_turn_start_endpoint(body: AgentModelRefineRequest, request: Request) -> dict[str, Any]:
    from . import agent_model_jobs
    from .api import _extract_port_from_host

    req_port = request.url.port or _extract_port_from_host(request.headers.get("host") or "")
    try:
        turn = await run_in_threadpool(
            agent_model_jobs.start_refine_turn,
            _get_store(request),
            asset_id=body.assetId,
            instruction=body.instruction,
            parts=body.parts,
            snips=body.snips,
            reference_image_base64=body.referenceImageBase64,
            attachments=body.attachments,
            job_id=body.jobId,
            mcp_port=req_port,
            cli=body.cli,
            budget=body.budget,
        )
        return {"ok": True, "turn": turn}
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


class AgentBudgetEstimateRequest(BaseModel):
    prompt: str = Field(default="", max_length=1200)
    platform: Literal["pc", "mobile"] = "pc"
    imageBase64: str | None = Field(default=None, max_length=35_000_000)
    assetId: str | None = Field(default=None, max_length=128)
    cli: str | None = Field(default=None, max_length=32)


@router.post("/production/agent-model/estimate-budget")
async def agent_model_estimate_budget_endpoint(body: AgentBudgetEstimateRequest, request: Request) -> dict[str, Any]:
    from . import agent_model_jobs

    return await run_in_threadpool(
        agent_model_jobs.estimate_modeling_budget,
        _get_store(request),
        prompt=body.prompt,
        platform=body.platform,
        image_base64=body.imageBase64,
        asset_id=body.assetId,
        cli=body.cli,
    )


@router.get("/production/agent-model/capabilities")
async def agent_model_capabilities_endpoint(request: Request) -> dict[str, Any]:
    from . import agent_model_jobs

    return {"ok": True, **(await run_in_threadpool(agent_model_jobs.capabilities, _get_store(request)))}


@router.get("/production/agent-model/settings")
async def agent_model_get_settings_endpoint(request: Request) -> dict[str, Any]:
    from . import agent_model_jobs

    return {"ok": True, **(await run_in_threadpool(agent_model_jobs.get_cli_settings, _get_store(request)))}


class EngineFolderRemoveRequest(BaseModel):
    path: str = Field(min_length=1, max_length=2048)


@router.get("/production/agent-model/engine-folders")
async def agent_engine_folders_endpoint(request: Request) -> dict[str, Any]:
    """Engine project folders an agent may publish into (the ones chosen in the app), most recently used first."""
    from . import engine_projects

    return {"ok": True, "folders": await run_in_threadpool(engine_projects.entries, _get_store(request))}


@router.post("/production/agent-model/engine-folders/remove")
async def agent_engine_folder_remove_endpoint(body: EngineFolderRemoveRequest, request: Request) -> dict[str, Any]:
    from . import engine_projects

    store = _get_store(request)
    removed = await run_in_threadpool(engine_projects.remove, store, body.path)
    return {"ok": True, "removed": removed, "folders": await run_in_threadpool(engine_projects.entries, store)}


@router.put("/production/agent-model/settings")
async def agent_model_save_settings_endpoint(body: AgentCliSettingsRequest, request: Request) -> dict[str, Any]:
    from . import agent_model_jobs

    saved = await run_in_threadpool(
        agent_model_jobs.save_cli_settings,
        _get_store(request),
        preferred_cli=body.preferredCli,
        timeout_minutes=body.timeoutMinutes,
        custom_cli_name=body.customCliName,
        custom_cli_command=body.customCliCommand,
        custom_cli_args=body.customCliArgs,
        allow_unrestricted=body.allowUnrestricted,
        component_parallel_mode=body.componentParallelMode,
        component_parallel_concurrency=body.componentParallelConcurrency,
    )
    return {"ok": True, **saved}


@router.post("/production/agent-model/generate-sheet")
async def agent_model_generate_sheet_endpoint(body: GenerateSheetRequest, request: Request) -> dict[str, Any]:
    from . import ai_keys

    return await run_in_threadpool(
        ai_keys.generate_four_view_sheet,
        _get_store(request),
        body.prompt,
        source=body.source,
        size=body.size,
    )


@router.post("/production/export/preflight")
async def export_preflight_endpoint(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    from . import paid_export

    store = _get_store(request)
    raw_assets = payload.get("assetIds")
    asset_ids = [str(a).strip() for a in raw_assets if str(a).strip()] if isinstance(raw_assets, list) else []
    raw_vfx = payload.get("vfxItems") or payload.get("items")
    vfx_items = [it for it in raw_vfx if isinstance(it, dict)] if isinstance(raw_vfx, list) else []
    scene_id = str(payload.get("sceneId") or "").strip() or None
    target = str(payload.get("target") or "export").strip()[:64] or "export"
    return await run_in_threadpool(
        paid_export.preflight_export,
        store,
        target=target,
        asset_ids=asset_ids,
        vfx_items=vfx_items,
        scene_id=scene_id,
    )


@router.post("/production/assets/{asset_id}/export")
async def export_model_asset_endpoint(asset_id: str, body: AssetExportRequest, request: Request) -> dict[str, Any]:
    from . import deliver, paid_export

    store = _get_store(request)
    cid = _validate_asset_id(asset_id, tr("模型资产"))
    asset = _check_existing_asset(store, cid, tr("模型资产"))
    if body.format in ("glb", "gltf") and body.engine == "generic":
        export_auth = paid_export.authorize_export(
            store,
            target=f"asset_{body.format}",
            asset_ids=[cid],
            expected_credits=body.expectedCredits,
        )
        lic_fields = export_auth.manifest_fields()
        out: dict[str, Any] = {
            "ok": True,
            "assetId": cid,
            "format": body.format,
            "engine": "generic",
            **lic_fields,
            "downloadUrl": f"/assets/{cid}/file?export=1",
        }
        if not asset.get("protected"):
            out["path"] = str(store.asset_path(cid))
        return out

    def _run_deliver() -> dict[str, Any]:
        with _open_existing_asset(store, cid, tr("模型资产")) as src_path:
            return deliver.deliver_session(
                store,
                f"export_{cid[:16]}",
                source_path=src_path,
                source_asset_id=cid,
                category=body.category,
                platform=body.platform,
                engines=[body.engine],
                formats=[body.format],
                expected_credits=body.expectedCredits,
            )

    res = await run_in_threadpool(_run_deliver)
    lic_fields = {k: res[k] for k in ("licence", "licenceUntil", "accountCode") if res.get(k)}
    return {"ok": True, "assetId": cid, "format": body.format, "engine": body.engine, **lic_fields, "delivery": res}


@router.post("/production/assets/batch-export")
async def batch_export_assets_endpoint(body: AssetBatchExportRequest, request: Request) -> dict[str, Any]:
    from . import paid_export

    store = _get_store(request)
    validated: list[tuple[str, dict[str, Any]]] = []
    for raw_id in body.assetIds:
        cid = _validate_asset_id(raw_id, tr("模型资产"))
        asset = _check_existing_asset(store, cid, tr("模型资产"))
        validated.append((cid, asset))
    export_auth = paid_export.authorize_export(
        store,
        target=f"batch_{body.engine}_{body.format}",
        asset_ids=[cid for cid, _ in validated],
        expected_credits=body.expectedCredits,
    )
    lic_fields = export_auth.manifest_fields()
    items = []
    for cid, asset in validated:
        row: dict[str, Any] = {"assetId": cid, "format": body.format, "engine": body.engine,
                               "downloadUrl": f"/assets/{cid}/file?export=1", **lic_fields}
        if not asset.get("protected"):
            row["path"] = str(store.asset_path(cid))
        items.append(row)
    return {"ok": True, **lic_fields, "count": len(items), "items": items}


@router.post("/production/agent-model/start")
async def agent_model_start_endpoint(body: AgentModelStartRequest, request: Request) -> dict[str, Any]:
    from . import agent_model_jobs, projects
    from .api import _extract_port_from_host

    store = _get_store(request)
    req_port = request.url.port or _extract_port_from_host(request.headers.get("host") or "")
    job = await run_in_threadpool(
        agent_model_jobs.start_job,
        store,
        image_base64=body.imageBase64,
        prompt=body.prompt,
        name=body.name,
        cli=body.cli,
        mcp_port=req_port,
        component_workflow=body.componentWorkflow,
        single_quality=body.singleQuality,
        budget=body.budget,
        parallel_mode=body.parallelMode,
        parallel_concurrency=body.parallelConcurrency,
    )
    if job and job.get("id"):
        projects.record_item(store, "model_job", str(job["id"]))
    return {"ok": True, "job": job}


@router.get("/production/agent-model/jobs")
async def agent_model_list_endpoint(request: Request, limit: int = 30, project: str | None = None) -> dict[str, Any]:
    from . import agent_model_jobs, projects

    store = _get_store(request)
    raw = await run_in_threadpool(agent_model_jobs.list_jobs, store, max(limit * 4, 120))
    am_jobs = projects.filter_items(store, "model_job", [j for j in raw if not str(j.get("id", "")).startswith("sa_")], project=project)
    sa_jobs = projects.filter_items(store, "single_asset", [j for j in raw if str(j.get("id", "")).startswith("sa_")], project=project)
    merged = sorted([*am_jobs, *sa_jobs], key=lambda j: float(j.get("createdAt") or 0), reverse=True)[: max(1, int(limit))]
    return {"jobs": merged}


@router.get("/production/agent-model/jobs/{job_id}")
async def agent_model_get_endpoint(job_id: str, request: Request) -> dict[str, Any]:
    from . import agent_model_jobs

    job = await run_in_threadpool(agent_model_jobs.get_job, _get_store(request), job_id)
    return {"job": job}


@router.get("/production/agent-model/jobs/{job_id}/components")
def agent_model_components_endpoint(job_id: str, request: Request):
    from .agent_model_jobs import component_status

    return {"ok": True, "data": component_status(_get_store(request), job_id)}


@router.get("/production/agent-model/jobs/{job_id}/components/{set_id}/{component_id}.png")
def agent_model_component_image(job_id: str, set_id: str, component_id: str, request: Request):
    from .agent_model_jobs import component_image

    path = component_image(_get_store(request), job_id, set_id, component_id)
    return FileResponse(path, media_type="image/png")


@router.get("/production/agent-model/jobs/{job_id}/log")
async def agent_model_log_endpoint(job_id: str, request: Request, tail: int = 200) -> dict[str, Any]:
    from . import agent_model_jobs

    return await run_in_threadpool(agent_model_jobs.read_job_log, _get_store(request), job_id, tail)


@router.delete("/production/agent-model/jobs/{job_id}")
async def agent_model_delete_endpoint(job_id: str, request: Request) -> dict[str, Any]:
    from . import agent_model_jobs, projects

    store = _get_store(request)
    res = await run_in_threadpool(agent_model_jobs.delete_job, store, job_id)
    projects.remove_item(store, "single_asset" if job_id.startswith("sa_") else "model_job", job_id)
    return res


@router.post("/production/agent-model/jobs/{job_id}/cancel")
async def agent_model_cancel_endpoint(job_id: str, request: Request) -> dict[str, Any]:
    from . import agent_model_jobs

    job = await run_in_threadpool(agent_model_jobs.cancel_job, _get_store(request), job_id)
    return {"ok": True, "job": job}


@router.post("/production/agent-model/jobs/{job_id}/retry")
async def agent_model_retry_endpoint(job_id: str, request: Request) -> dict[str, Any]:
    from . import agent_model_jobs, projects
    from .api import _extract_port_from_host

    store = _get_store(request)
    req_port = request.url.port or _extract_port_from_host(request.headers.get("host") or "")
    job = await run_in_threadpool(agent_model_jobs.retry_job, store, job_id, mcp_port=req_port)
    if job and job.get("id"):
        projects.record_item(store, "model_job", str(job["id"]))
    return {"ok": True, "job": job}


@router.post("/production/agent-model/jobs/{job_id}/resume")
async def agent_model_resume_endpoint(job_id: str, request: Request) -> dict[str, Any]:
    import threading

    from . import agent_model_jobs, projects
    from .api import _extract_port_from_host
    from .i18n import current_locale, use_locale

    store = _get_store(request)
    req_port = request.url.port or _extract_port_from_host(request.headers.get("host") or "")
    locale = current_locale()

    def _run() -> None:
        with use_locale(locale):
            try:
                agent_model_jobs.run_component_parallel_job(store, job_id, mcp_port=req_port, resume=True)
            except Exception:
                pass

    job = await run_in_threadpool(agent_model_jobs.get_job, store, job_id)
    threading.Thread(
        target=projects.copy_project_context(store).run,
        args=(_run,),
        daemon=True,
        name=f"agent-parallel-resume-{job_id}",
    ).start()
    return {"ok": True, "job": job}


@router.get("/production/agent-model/media/{job_id}/{filename}")
def agent_model_media_endpoint(job_id: str, filename: str, request: Request):
    from . import agent_model_jobs

    path = agent_model_jobs.get_media_path(_get_store(request), job_id, filename)
    media_type = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else ("image/webp" if path.suffix.lower() == ".webp" else "image/png")
    return FileResponse(path, media_type=media_type)


# ---------------------------------------------------------------------------
# Sound-class SFX Studio, Mastering & Auto-Foley Routes
# ---------------------------------------------------------------------------

class SfxSynthesizeRequest(BaseModel):
    soundClass: str | None = Field(default=None, max_length=32)
    material: str | None = Field(default=None, max_length=32)
    weight: str | None = Field(default=None, max_length=16)
    source: Literal["recipe", "library"] | None = None
    prompt: str = Field(default="", max_length=300)
    category: Literal["sfx", "ambient", "voice"] | None = None
    durationSec: float | None = Field(default=None, ge=0.2, le=30.0)
    params: dict[str, Any] | None = None
    layers: dict[str, Any] | None = None
    seed: int | None = None
    variations: int = Field(default=1, ge=1, le=4)
    name: str | None = Field(default=None, max_length=120)


class SfxMasterRequest(BaseModel):
    soundClass: str = Field(..., min_length=1, max_length=32)


class SfxRenameRequest(BaseModel):
    name: str = Field(default="", max_length=256)


class SfxExportSetRequest(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=16)
    name: str = Field(default="sfx", max_length=64)
    format: Literal["wav", "ogg"] = "wav"


@router.get("/production/sfx/status")
def sfx_status_endpoint(request: Request) -> dict[str, Any]:
    from . import sfx_engine

    return sfx_engine.get_sfx_engine_status(_get_store(request))


@router.get("/production/sfx/classes")
def sfx_classes_endpoint() -> dict[str, Any]:
    from . import sfx_engine

    return sfx_engine.list_sound_classes()


@router.get("/production/sfx/library")
async def sfx_library_endpoint(request: Request, project: str | None = None) -> dict[str, Any]:
    from . import sfx_engine

    items = await run_in_threadpool(sfx_engine.list_audio, _get_store(request), project=project)
    return {"items": items}


@router.post("/production/sfx/synthesize")
async def sfx_synthesize_endpoint(body: SfxSynthesizeRequest, request: Request) -> dict[str, Any]:
    from . import planner, sfx_engine

    store = _get_store(request)
    kwargs = dict(params=body.params, layers=body.layers, seed=body.seed, variations=body.variations, name=body.name,
                  duration_sec=body.durationSec, category=body.category, source=body.source)
    if body.soundClass:
        return await run_in_threadpool(sfx_engine.synthesize, store, sound_class=body.soundClass,
                                       material=body.material, weight=body.weight, description=body.prompt.strip(), **kwargs)
    clean_prompt = body.prompt.strip()
    if not clean_prompt:
        raise HTTPException(status_code=422, detail=tr("请选择声音类别或描述要生成的声音"))
    try:
        planned = await run_in_threadpool(planner.plan_sound, clean_prompt, store=store)
    except PlannerValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.user_message) from exc
    except PlannerUnavailableError as exc:
        raise HTTPException(status_code=503, detail=exc.user_message) from exc
    except PlannerTimeoutError as exc:
        raise HTTPException(status_code=504, detail=exc.user_message) from exc
    except PlannerError as exc:
        raise HTTPException(status_code=502, detail=exc.user_message) from exc
    return await run_in_threadpool(
        sfx_engine.synthesize,
        store,
        sound_class=planned["soundClass"],
        material=body.material if body.material is not None else planned["material"],
        weight=body.weight if body.weight is not None else planned["weight"],
        description=clean_prompt,
        **kwargs,
    )


@router.get("/production/sfx/file/{audio_id}")
def sfx_file_endpoint(audio_id: str, request: Request, format: Literal["wav", "ogg"] = "wav"):
    from . import sfx_engine

    data, media_type, ext = sfx_engine.export_audio(_get_store(request), audio_id, format)
    return Response(content=data, media_type=media_type, headers={"Cache-Control": "no-store"})


@router.post("/production/sfx/{audio_id}/master")
async def sfx_master_endpoint(audio_id: str, body: SfxMasterRequest, request: Request) -> dict[str, Any]:
    from . import sfx_engine

    return await run_in_threadpool(sfx_engine.master_audio, _get_store(request), audio_id, body.soundClass)


@router.post("/production/sfx/{audio_id}/rename")
async def sfx_rename_endpoint(audio_id: str, body: SfxRenameRequest, request: Request) -> dict[str, Any]:
    from . import sfx_engine

    return {"ok": True, "audio": await run_in_threadpool(sfx_engine.rename_audio, _get_store(request), audio_id, body.name)}


@router.post("/production/sfx/export-set")
async def sfx_export_set_endpoint(body: SfxExportSetRequest, request: Request) -> Response:
    from . import sfx_engine

    data = await run_in_threadpool(sfx_engine.export_set, _get_store(request), body.ids, body.name, body.format)
    return Response(content=data, media_type="application/zip", headers={"Cache-Control": "no-store"})


@router.delete("/production/sfx/{audio_id}")
async def sfx_delete_endpoint(audio_id: str, request: Request) -> dict[str, Any]:
    from . import sfx_engine

    return await run_in_threadpool(sfx_engine.delete_audio, _get_store(request), audio_id)


@router.post("/production/sfx/auto-foley")
async def sfx_auto_foley_endpoint(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    from . import sfx_engine

    return await run_in_threadpool(sfx_engine.plan_auto_foley, _get_store(request), payload)


# ---------------------------------------------------------------------------
# Scene Director AI Frame Editing & Scene Bundle Export Routes
# ---------------------------------------------------------------------------

@router.post("/production/scene/ai-frame-edit")
async def scene_ai_frame_edit_endpoint(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    from . import scene_director

    try:
        return await run_in_threadpool(scene_director.ai_edit_scene_frame, _get_store(request), payload)
    except Problem as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    except PlannerValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.user_message) from exc
    except PlannerUnavailableError as exc:
        raise HTTPException(status_code=503, detail=exc.user_message) from exc
    except PlannerTimeoutError as exc:
        raise HTTPException(status_code=504, detail=exc.user_message) from exc
    except PlannerError as exc:
        raise HTTPException(status_code=502, detail=exc.user_message) from exc


@router.post("/production/scene/export-bundle")
async def scene_export_bundle_endpoint(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    from . import scene_director

    return await run_in_threadpool(scene_director.export_scene_bundle, _get_store(request), payload)


