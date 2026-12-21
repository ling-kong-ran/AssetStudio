from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from .i18n import tr
from .workflow import procs

DEFAULT_AGY_MODEL = (os.environ.get("ASSET_STUDIO_AGY_MODEL") or "gemini-4-neon-high").strip() or "gemini-4-neon-high"
DEFAULT_PLANNER_TIMEOUT = 120.0
MAX_PROMPT_LENGTH = 2000
MAX_SUBPROCESS_OUTPUT_BYTES = 4 * 1024 * 1024
MAX_MODEL_OBJECTS = 64
MIN_MOTION_DURATION = 0.2
MAX_MOTION_DURATION = 20.0
MOTION_FPS = 30
MAX_MOTION_POSES = 240
MAX_VFX_GRAPH_BYTES = 256 * 1024
MAX_VFX_GRAPH_DEPTH = 12
MAX_VFX_COLLECTION_ITEMS = 64

ALLOWED_SHAPES = frozenset({"cube", "sphere", "cylinder", "cone", "torus"})
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
SAFE_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
FENCE_RE = re.compile(r"^```(?:json|JSON)?\s*\r?\n(.*?)\r?\n?```\s*$", re.DOTALL)
SANDBOX_FLAG_RE = re.compile(r"(?:^|\s)--sandbox(?:\s|,|=|$)")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

STANDARD_HUMANOID_JOINTS: tuple[str, ...] = (
    "Hips",
    "Spine",
    "Chest",
    "UpperChest",
    "Neck",
    "Head",
    "LeftShoulder",
    "LeftUpperArm",
    "LeftLowerArm",
    "LeftHand",
    "RightShoulder",
    "RightUpperArm",
    "RightLowerArm",
    "RightHand",
    "LeftUpperLeg",
    "LeftLowerLeg",
    "LeftFoot",
    "LeftToes",
    "RightUpperLeg",
    "RightLowerLeg",
    "RightFoot",
    "RightToes",
)


_VFX_STRUCTURAL_COLLECTIONS = frozenset({"layers", "nodes", "emitters", "passes", "stages"})


_SANDBOX_CACHE_LOCK = threading.Lock()
_SANDBOX_SUPPORT_CACHE: dict[str, bool] = {}


class PlannerError(RuntimeError):
    def __init__(self, user_message: str, detail: str = "") -> None:
        super().__init__(detail or user_message)
        self.user_message = user_message
        self.detail = detail


class PlannerUnavailableError(PlannerError):
    pass


class PlannerTimeoutError(PlannerError):
    pass


class PlannerValidationError(PlannerError):
    pass


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_finite_float(value: Any, min_val: float, max_val: float, field_name: str) -> float:
    if not _is_real_number(value):
        raise PlannerValidationError(tr("字段 {field_name} 必须是有效有限数值", field_name=field_name))
    num = float(value)
    if num < min_val or num > max_val:
        raise PlannerValidationError(tr("字段 {field_name} 超出允许范围 [{min_val}, {max_val}]", field_name=field_name, min_val=min_val, max_val=max_val))
    return num


def validate_finite_int(value: Any, min_val: int, max_val: int, field_name: str) -> int:
    if not _is_real_number(value):
        raise PlannerValidationError(tr("字段 {field_name} 必须是有效整数", field_name=field_name))
    fval = float(value)
    ival = int(round(fval))
    if abs(fval - ival) > 1e-6:
        raise PlannerValidationError(tr("字段 {field_name} 必须是整数", field_name=field_name))
    if ival < min_val or ival > max_val:
        raise PlannerValidationError(tr("字段 {field_name} 超出允许范围 [{min_val}, {max_val}]", field_name=field_name, min_val=min_val, max_val=max_val))
    return ival


def validate_vec(value: Any, length: int, min_val: float, max_val: float, field_name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise PlannerValidationError(tr("字段 {field_name} 必须是长度为 {length} 的数值数组", field_name=field_name, length=length))
    return [validate_finite_float(item, min_val, max_val, f"{field_name}[{idx}]") for idx, item in enumerate(value)]


def validate_hex_color(value: Any, default: str | None = None) -> str:
    if value is None and default is not None:
        return default.lower()
    if not isinstance(value, str):
        raise PlannerValidationError(tr("颜色值必须是 #RRGGBB 格式的字符串"))
    cleaned = value.strip()
    if not HEX_COLOR_RE.fullmatch(cleaned):
        raise PlannerValidationError(tr("颜色格式无效，请使用 #RRGGBB"))
    return cleaned.lower()


def validate_prompt(prompt: Any) -> str:
    if not isinstance(prompt, str):
        raise PlannerValidationError(tr("提示词必须是文本"))
    cleaned = CONTROL_CHARS_RE.sub("", prompt).strip()
    if not cleaned:
        raise PlannerValidationError(tr("提示词不能为空"))
    if len(cleaned) > MAX_PROMPT_LENGTH:
        raise PlannerValidationError(tr("提示词过长，最多允许 {MAX_PROMPT_LENGTH} 个字符", MAX_PROMPT_LENGTH=MAX_PROMPT_LENGTH))
    return cleaned


def sanitize_name(value: Any, fallback: str, max_len: int = 60) -> str:
    if not isinstance(value, str):
        return fallback[:max_len]
    cleaned = CONTROL_CHARS_RE.sub("", value).strip()
    cleaned = re.sub(r"[\\/:*?\"<>|]", "_", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    if not cleaned:
        return fallback[:max_len]
    return cleaned[:max_len]


def get_humanoid_joints() -> tuple[str, ...]:
    try:
        from core_daemon import motion_engine as _motion_engine

        raw_joints = getattr(_motion_engine, "JOINTS", None)
        if isinstance(raw_joints, Mapping):
            items = [str(k) for k in raw_joints.keys() if isinstance(k, str) and k.strip()]
            if items:
                return tuple(items)
        elif isinstance(raw_joints, (list, tuple, set, frozenset)):
            items = [str(j) for j in raw_joints if isinstance(j, str) and j.strip()]
            if items:
                return tuple(items)
    except Exception:
        pass
    return STANDARD_HUMANOID_JOINTS


def kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    pid = proc.pid
    if os.name == "nt":
        try:
            sys_root = os.environ.get("SystemRoot", r"C:\Windows")
            taskkill = Path(sys_root) / "System32" / "taskkill.exe"
            exe = str(taskkill) if taskkill.is_file() else (shutil.which("taskkill") or "taskkill")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                [exe, "/F", "/T", "/PID", str(pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                check=False,
                shell=False,
                creationflags=creationflags,
            )
        except Exception:
            pass
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except Exception:
            pass
    try:
        if proc.poll() is None:
            proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=3.0)
    except Exception:
        pass


def run_subprocess_bounded(
    cmd: Sequence[str],
    *,
    cwd: Path,
    stdin_bytes: bytes | None = None,
    timeout: float = 120.0,
    env: Mapping[str, str] | None = None,
    max_output_bytes: int = MAX_SUBPROCESS_OUTPUT_BYTES,
    stop_on_result_event: bool = False,
    on_stdout_line: Callable[[str], None] | None = None,
    on_stderr_line: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, bytes, bytes, bool]:
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "stdin": subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "shell": False,
        "env": dict(env) if env is not None else None,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(list(cmd), **popen_kwargs)
    procs.started(proc.pid, str(cmd[0]))
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    result_seen = threading.Event()

    def _read_stdout() -> None:
        assert proc.stdout is not None
        total = 0
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                if total < max_output_bytes:
                    take = line[: max_output_bytes - total]
                    stdout_chunks.append(take)
                    total += len(take)
                decoded: str | None = None
                if on_stdout_line is not None:
                    decoded = line.decode("utf-8", errors="replace")
                    try:
                        on_stdout_line(decoded)
                    except Exception:
                        pass
                if stop_on_result_event and b"result" in line:
                    try:
                        obj = json.loads(decoded if decoded is not None else line.decode("utf-8", errors="replace"))
                        if isinstance(obj, dict) and obj.get("event") == "result":
                            result_seen.set()
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    def _read_stderr() -> None:
        assert proc.stderr is not None
        total = 0
        try:
            while True:
                chunk = proc.stderr.readline() if on_stderr_line is not None else proc.stderr.read(8192)
                if not chunk:
                    break
                if total < max_output_bytes:
                    take = chunk[: max_output_bytes - total]
                    stderr_chunks.append(take)
                    total += len(take)
                if on_stderr_line is not None:
                    try:
                        on_stderr_line(chunk.decode("utf-8", errors="replace"))
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            try:
                proc.stderr.close()
            except Exception:
                pass

    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err = threading.Thread(target=_read_stderr, daemon=True)
    t_out.start()
    t_err.start()

    def _write_stdin() -> None:
        if proc.stdin is None:
            return
        try:
            if stdin_bytes:
                proc.stdin.write(stdin_bytes)
                proc.stdin.flush()
        except Exception:
            pass
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    t_in: threading.Thread | None = None
    if stdin_bytes is not None:
        t_in = threading.Thread(target=_write_stdin, daemon=True)
        t_in.start()

    deadline = time.monotonic() + max(1.0, float(timeout))
    timed_out = False
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                kill_process_tree(proc)
                break
            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                kill_process_tree(proc)
                break
            if stop_on_result_event and result_seen.is_set():
                grace_end = min(deadline, now + 2.0)
                while proc.poll() is None and time.monotonic() < grace_end:
                    time.sleep(0.05)
                if proc.poll() is None:
                    kill_process_tree(proc)
                break
            time.sleep(0.05)
    finally:
        if proc.poll() is None:
            kill_process_tree(proc)
        procs.ended(proc.pid)
        if t_in is not None:
            t_in.join(timeout=1.0)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    return (proc.returncode if proc.returncode is not None else -1, b"".join(stdout_chunks), b"".join(stderr_chunks), timed_out)


def find_agy_executable() -> Path:
    candidates: list[Path] = []
    for env_key in ("ASSET_STUDIO_AGY", "AGY_BIN"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            p = Path(raw)
            if p.is_file():
                return p
            if p.is_dir():
                candidates.extend([p / "agy.exe", p / "agy"])

    if os.name == "nt":
        for name in ("agy.exe", "agy"):
            found = shutil.which(name)
            if found:
                p = Path(found)
                if p.suffix.lower() == ".exe" and p.is_file():
                    return p
                candidates.append(p)
        home = Path.home()
        local_app = os.environ.get("LOCALAPPDATA", "")
        prog_files = os.environ.get("ProgramFiles", "")
        win_paths = [
            home / ".local" / "bin" / "agy.exe",
            home / ".gemini" / "antigravity-cli" / "bin" / "agy.exe",
            home / ".gemini" / "antigravity" / "bin" / "agy.exe",
        ]
        if local_app:
            la = Path(local_app)
            win_paths.extend(
                [
                    la / "Programs" / "antigravity" / "agy.exe",
                    la / "Programs" / "Antigravity" / "agy.exe",
                    la / "Programs" / "agy" / "agy.exe",
                    la / "Antigravity" / "agy.exe",
                    la / "antigravity-cli" / "agy.exe",
                ]
            )
        if prog_files:
            pf = Path(prog_files)
            win_paths.extend(
                [
                    pf / "Antigravity" / "agy.exe",
                    pf / "Google" / "Antigravity" / "agy.exe",
                ]
            )
        candidates.extend(win_paths)
    else:
        found = shutil.which("agy")
        if found:
            p = Path(found)
            if p.is_file():
                return p
        candidates.extend([Path.home() / ".local" / "bin" / "agy", Path("/usr/local/bin/agy")])

    for cand in candidates:
        try:
            if cand.is_file():
                if os.name == "nt" and cand.suffix.lower() in {".cmd", ".bat"}:
                    sibling_exe = cand.with_suffix(".exe")
                    if sibling_exe.is_file():
                        return sibling_exe
                    continue
                return cand
        except OSError:
            continue

    raise PlannerUnavailableError(
        tr("未找到本地 AGY CLI（agy），请安装 Antigravity CLI 并加入 PATH，或设置 ASSET_STUDIO_AGY 环境变量"),
        "AGY CLI executable not found",
    )


def _supports_sandbox(agy_exe: Path) -> bool:
    key = str(agy_exe.resolve())
    with _SANDBOX_CACHE_LOCK:
        if key in _SANDBOX_SUPPORT_CACHE:
            return _SANDBOX_SUPPORT_CACHE[key]

    supported = False
    try:
        with tempfile.TemporaryDirectory(prefix="assetstudio_agy_probe_") as tmp_dir:
            rc, out, err, timed_out = run_subprocess_bounded(
                [str(agy_exe), "--help"],
                cwd=Path(tmp_dir),
                stdin_bytes=None,
                timeout=10.0,
                env=_build_isolated_env(),
                max_output_bytes=256 * 1024,
            )
            if not timed_out and rc in (0, 1, 2):
                help_text = (out + b"\n" + err).decode("utf-8", errors="replace")
                supported = bool(SANDBOX_FLAG_RE.search(help_text))
    except Exception:
        supported = False

    with _SANDBOX_CACHE_LOCK:
        _SANDBOX_SUPPORT_CACHE[key] = supported
    return supported


def _build_isolated_env() -> dict[str, str]:
    env = dict(os.environ)
    for var in ("PWD", "INIT_CWD", "AGY_WORKSPACE", "AGY_PROJECT_ROOT"):
        env.pop(var, None)
    return env


def _strip_fences_and_parse_json(raw_text: str, *, object_pairs_hook=None) -> dict[str, Any]:
    if not isinstance(raw_text, str):
        raise PlannerValidationError(tr("规划服务未返回有效文本内容"))
    text = raw_text.lstrip("\ufeff").strip()
    if not text:
        raise PlannerValidationError(tr("规划服务返回为空，请重试"))

    match = FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    elif text.startswith("```"):  # handle single-line or slightly malformed outer fences
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()

    decoder = json.JSONDecoder(parse_constant=_reject_non_finite, object_pairs_hook=object_pairs_hook)
    try:
        parsed = decoder.decode(text)
    except Exception:
        start = text.find("{")
        if start < 0:
            raise PlannerValidationError(tr("规划结果不是有效的 JSON 对象"))
        try:
            parsed, end_idx = decoder.raw_decode(text, start)
        except Exception as exc:
            raise PlannerValidationError(tr("规划结果 JSON 解析失败，请重试"), str(exc)) from exc
        trailing = text[end_idx:].strip()
        if trailing and trailing.startswith("{"):
            raise PlannerValidationError(tr("规划结果包含多余的 JSON 内容"))

    if not isinstance(parsed, dict):
        raise PlannerValidationError(tr("规划结果顶层必须是 JSON 对象"))
    return parsed


def _invoke_agy_json(
    prompt_text: str,
    *,
    timeout: float = DEFAULT_PLANNER_TIMEOUT,
    model: str | None = None,
    study_png: bytes | None = None,
    store: Any = None,
) -> dict[str, Any]:
    """Single-turn JSON invocation routed through the unified local Agent CLI runtime."""
    from . import agent_cli

    return agent_cli.invoke_json(
        prompt_text,
        store=store,
        timeout=timeout,
        model=model,
        study_png=study_png,
    )


def validate_model_spec(raw: Any, fallback_name: str = "model") -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise PlannerValidationError(tr("模型规划结果必须是 JSON 对象"))
    objects_raw = raw.get("objects")
    if not isinstance(objects_raw, list) or not objects_raw:
        raise PlannerValidationError(tr("模型规划结果缺少有效的 objects 列表"))
    if len(objects_raw) > MAX_MODEL_OBJECTS:
        raise PlannerValidationError(tr("模型部件数量超过上限（最多 {MAX_MODEL_OBJECTS} 个）", MAX_MODEL_OBJECTS=MAX_MODEL_OBJECTS))

    spec_name = sanitize_name(raw.get("name"), fallback_name, max_len=60)
    validated_objects: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for idx, item in enumerate(objects_raw):
        if not isinstance(item, Mapping):
            raise PlannerValidationError(tr("第 {index} 个模型部件必须是对象", index=idx + 1))
        shape_raw = item.get("shape")
        if not isinstance(shape_raw, str) or shape_raw.strip().lower() not in ALLOWED_SHAPES:
            raise PlannerValidationError(tr("第 {index} 个部件包含不支持的几何形状", index=idx + 1))
        shape = shape_raw.strip().lower()

        part_name = sanitize_name(item.get("name"), f"{shape}_{idx + 1}", max_len=48)
        base_part_name = part_name
        suffix = 2
        while part_name in seen_names:
            part_name = f"{base_part_name[:42]}_{suffix}"
            suffix += 1
        seen_names.add(part_name)

        position = validate_vec(item.get("position"), 3, -50.0, 50.0, f"objects[{idx}].position")
        size = validate_vec(item.get("size"), 3, 0.01, 50.0, f"objects[{idx}].size")
        rot_raw = item.get("rotation", [0.0, 0.0, 0.0])
        rotation = validate_vec(rot_raw, 3, -360.0, 360.0, f"objects[{idx}].rotation")
        color = validate_hex_color(item.get("color"), default="#cccccc")

        validated_objects.append(
            {
                "name": part_name,
                "shape": shape,
                "position": position,
                "size": size,
                "rotation": rotation,
                "color": color,
            }
        )

    return {"name": spec_name, "objects": validated_objects}


def validate_motion_plan(
    raw: Any,
    allowed_joints: Sequence[str] | None = None,
    fallback_name: str = "motion",
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise PlannerValidationError(tr("动作规划结果必须是 JSON 对象"))
    joints_set = set(allowed_joints or get_humanoid_joints())

    fps_raw = raw.get("fps", MOTION_FPS)
    fps = validate_finite_int(fps_raw, MOTION_FPS, MOTION_FPS, "fps")
    duration = validate_finite_float(raw.get("duration"), MIN_MOTION_DURATION, MAX_MOTION_DURATION, "duration")

    poses_raw = raw.get("poses")
    if not isinstance(poses_raw, list) or len(poses_raw) < 2:
        raise PlannerValidationError(tr("动作规划至少需要 2 个关键姿态"))
    if len(poses_raw) > MAX_MOTION_POSES:
        raise PlannerValidationError(tr("动作关键姿态数量超过上限（最多 {MAX_MOTION_POSES} 个）", MAX_MOTION_POSES=MAX_MOTION_POSES))

    normalized_poses: list[dict[str, Any]] = []
    total_valid_rotations = 0

    for idx, pose in enumerate(poses_raw):
        if not isinstance(pose, Mapping):
            raise PlannerValidationError(tr("第 {index} 个姿态必须是对象", index=idx + 1))
        t = validate_finite_float(pose.get("time"), 0.0, duration, f"poses[{idx}].time")
        root_raw = pose.get("root", [0.0, 0.0, 0.0])
        root = validate_vec(root_raw, 3, -20.0, 20.0, f"poses[{idx}].root")
        rot_map_raw = pose.get("rotations")
        if not isinstance(rot_map_raw, Mapping):
            raise PlannerValidationError(tr("第 {index} 个姿态缺少 rotations 映射", index=idx + 1))
        rotations: dict[str, list[float]] = {}
        for joint_key, euler in rot_map_raw.items():
            if not isinstance(joint_key, str) or joint_key not in joints_set:
                continue
            rotations[joint_key] = validate_vec(euler, 3, -360.0, 360.0, f"poses[{idx}].rotations.{joint_key}")
            total_valid_rotations += 1
        normalized_poses.append({"time": t, "root": root, "rotations": rotations})

    if total_valid_rotations == 0:
        raise PlannerValidationError(tr("动作规划不包含任何有效的人形骨骼旋转数据"))

    normalized_poses.sort(key=lambda item: item["time"])
    deduped: list[dict[str, Any]] = []
    for pose in normalized_poses:
        if deduped and abs(pose["time"] - deduped[-1]["time"]) < 1e-4:
            deduped[-1] = pose
        else:
            deduped.append(pose)

    if len(deduped) < 2:
        raise PlannerValidationError(tr("动作关键姿态时间点重复过多，至少需要 2 个不同时间点"))

    from .store import MOTION_CATEGORIES

    category = raw.get("motionCategory")
    if category not in MOTION_CATEGORIES:
        raise PlannerValidationError(tr("动作分类无效，应为 {allowed} 之一", allowed=", ".join(MOTION_CATEGORIES)))
    plan_name = sanitize_name(raw.get("name"), fallback_name, max_len=60)
    return {
        "name": plan_name,
        "motionCategory": category,
        "fps": fps,
        "duration": duration,
        "poses": deduped,
    }


def _check_json_depth_and_finiteness(obj: Any, depth: int = 0) -> None:
    if depth > MAX_VFX_GRAPH_DEPTH:
        raise PlannerValidationError(tr("特效图嵌套层级过深"))
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise PlannerValidationError(tr("特效图包含非法数值（NaN/Infinity）"))
        return
    if isinstance(obj, str):
        if len(obj) > 2048:
            raise PlannerValidationError(tr("特效图包含过长字符串"))
        return
    if isinstance(obj, list):
        if len(obj) > 256:
            raise PlannerValidationError(tr("特效图数组长度超过限制"))
        for elem in obj:
            _check_json_depth_and_finiteness(elem, depth + 1)
        return
    if isinstance(obj, Mapping):
        if len(obj) > 128:
            raise PlannerValidationError(tr("特效图对象键数量超过限制"))
        for k, v in obj.items():
            if not isinstance(k, str) or len(k) > 64:
                raise PlannerValidationError(tr("特效图键名无效"))
            _check_json_depth_and_finiteness(v, depth + 1)
        return
    raise PlannerValidationError(tr("特效图包含不支持的数据类型"))


def _graph_without_inline_images(graph: Mapping[str, Any]) -> Mapping[str, Any]:
    """Keep image bytes out of the graph structure budget and the text planner's prompt."""
    from .vfx_textures import MAX_BASE64_LENGTH, PNG_DATA_URL

    layers = graph.get("layers")
    if not isinstance(layers, list):
        return graph
    if len(layers) > MAX_VFX_COLLECTION_ITEMS:
        raise PlannerValidationError(tr("特效图 layers 数量超过上限"))
    compact_layers = list(layers)
    textured_ids = set()
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            continue
        if layer.get("id") not in ("surface", "particles", "energy") and not ("design" in graph and layer.get("id")==f"form{index}"):
            continue
        texture = layer.get("texture")
        url = texture.get("url") if isinstance(texture, Mapping) else None
        if not isinstance(url, str) or not url.startswith(PNG_DATA_URL):
            continue
        if len(url) > len(PNG_DATA_URL) + MAX_BASE64_LENGTH or layer["id"] in textured_ids:
            raise PlannerValidationError(tr("图层贴图过大或图层 ID 重复"))
        textured_ids.add(layer["id"])
        compact_layers[index] = {**layer, "texture": {k: v for k, v in texture.items() if k != "url"}}
    if "materialAtlas" in graph and "design" in graph:
        return {**graph, "layers": compact_layers,
                "materialAtlas": {k:v for k,v in graph["materialAtlas"].items() if k not in {"url","thickness"}}}
    return {**graph, "layers": compact_layers} if textured_ids else graph


def validate_vfx_graph_input(graph: Any) -> dict[str, Any]:
    if not isinstance(graph, Mapping):
        raise PlannerValidationError(tr("特效图必须是 JSON 对象"))
    if "design" in graph:
        from .vfx_design import validate
        try:
            validate(graph)
        except (TypeError, KeyError, ValueError, IndexError, AttributeError) as exc:
            raise PlannerValidationError(tr("特效组件无效，请检查类型、数量和关键帧"), str(exc)) from exc
    structure = _graph_without_inline_images(graph)
    try:
        encoded = json.dumps(structure, ensure_ascii=False, allow_nan=False)
    except Exception as exc:
        raise PlannerValidationError(tr("特效图包含非法数值或无法序列化"), str(exc)) from exc
    if len(encoded.encode("utf-8")) > MAX_VFX_GRAPH_BYTES:
        raise PlannerValidationError(tr("特效图体积超过限制"))
    _check_json_depth_and_finiteness(structure, 0)
    for col_key in _VFX_STRUCTURAL_COLLECTIONS:
        col_val = graph.get(col_key)
        if col_val is not None:
            if not isinstance(col_val, list) or len(col_val) > MAX_VFX_COLLECTION_ITEMS:
                raise PlannerValidationError(tr("特效图 {col_key} 数量超过上限", col_key=col_key))
    return copy.deepcopy(dict(graph))




VFX_PRIMARY_CATEGORIES: tuple[str, ...] = ("战斗特效", "环境特效", "交互特效")


def _should_use_agy() -> bool:
    mode = (os.environ.get("ASSET_STUDIO_PLANNER_MODE") or "auto").strip().lower()
    if mode in ("local", "offline", "deterministic", "fallback"):
        return False
    return True


def plan_motion(
    prompt: str,
    *,
    joints: Sequence[str] | None = None,
    timeout: float = DEFAULT_PLANNER_TIMEOUT,
    store: Any = None,
) -> dict[str, Any]:
    clean_prompt = validate_prompt(prompt)
    allowed_joints = tuple(joints) if joints else get_humanoid_joints()
    if not _should_use_agy():
        raise PlannerUnavailableError(tr("文字设计需要已连接的模型，请检查 Agent 设置"))
    joints_csv = ", ".join(allowed_joints)
    instruction = (
        "You are a humanoid skeletal animation planner. "
        "Do not use tools, files, or external resources. Return strict JSON only with no markdown or extra text.\n"
        "Output schema:\n"
        "{\"name\": \"short name\", \"motionCategory\": \"locomotion|combat|interact\", \"fps\": 30, \"duration\": 2.0, \"poses\": ["
        "{\"time\": 0.0, \"root\": [x, y, z], \"rotations\": {\"Hips\": [rx, ry, rz]}}]}" + "\n"
        f"Constraints: fps must be 30; duration in [0.2, 20.0] seconds; 2 to 60 key poses ordered by time in [0, duration]; "
        f"root offsets in meters [-20, 20]; all rotations are local Euler angles in degrees [-360, 360]; "
        f"ONLY use joint names from this exact list: [{joints_csv}].\n"
        f"User request: {clean_prompt}\n"
        "Return strict JSON only."
    )
    raw = _invoke_agy_json(instruction, timeout=min(timeout, 25.0), store=store)
    return validate_motion_plan(
        raw,
        allowed_joints=allowed_joints,
        fallback_name=sanitize_name(clean_prompt, "motion", max_len=32),
    )


def plan_vfx(
    prompt: str,
    kind: str,
    category: str | None,
    graph: dict[str, Any] | None = None,
    *,
    timeout: float = DEFAULT_PLANNER_TIMEOUT,
    mode: str = "auto",
    store=None,
    revision: str = "",
) -> dict[str, Any]:
    from . import agent_cli, vfx_design, vfx_direction, vfx_materials, vfx_model
    from .vfx_export import KINDS

    clean_prompt = validate_prompt(prompt)
    if not isinstance(kind, str):
        raise PlannerValidationError(tr("特效类型（kind）无效"))
    family = kind.strip().lower()
    if family != "auto" and family not in KINDS:
        raise PlannerValidationError(tr("未知特效类别"))
    if category not in (None, "", "auto", *VFX_PRIMARY_CATEGORIES):
        raise PlannerValidationError(tr("未知特效类别"))
    if graph is not None:
        graph = validate_vfx_graph_input(graph)
        if not graph.get("design"):
            raise PlannerValidationError(tr("需要组合特效图"))
    vfx_direction.require_model(mode)
    if graph and any(layer.get("medium") for layer in graph["layers"]):
        return vfx_materials.plan(store, clean_prompt, family, category, revision, graph)

    config = vfx_model.active(store)
    try:
        result = vfx_design.compose_ai(
            clean_prompt, family, category,
            lambda instruction: vfx_model.request(config, instruction, timeout=timeout, store=store),
            revision=revision, previous=graph, store=store,
        )
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise PlannerValidationError(tr("缺少特效分层方案"), str(exc)) from exc
    cli = "model" if config else (agent_cli.resolve_cli(store)[0] if store is not None else "agy")
    result.update(planner=cli, model=config["model"] if config else (vfx_model.plan_model() if cli == "agy" else cli))
    return result


def plan_sound(
    prompt: str,
    *,
    timeout: float = DEFAULT_PLANNER_TIMEOUT,
    mode: str = "auto",
    store: Any = None,
) -> dict[str, str]:
    """Ask the configured dialogue model to map a free-text sound description to (soundClass, material, weight)."""
    from . import sfx_classes, vfx_direction, vfx_model

    clean_prompt = validate_prompt(prompt)
    vfx_direction.require_model(mode)
    config = vfx_model.active(store)

    vocab_lines = []
    for cid, spec in sfx_classes.SOUND_CLASSES.items():
        mats = ", ".join(spec["materials"]) if spec["materials"] else "(none; use empty string \"\")"
        vocab_lines.append(f"- {cid}: materials=[{mats}]")
    weights_csv = ", ".join(sfx_classes.WEIGHTS)
    instruction = (
        "You are a game sound designer selecting an explicit sound specification.\n"
        "Do not use tools, files, or external resources. Return strict JSON only with no markdown or extra text.\n"
        "Output schema:\n"
        "{\"soundClass\": \"<class>\", \"material\": \"<material or empty string>\", \"weight\": \"<weight>\"}\n"
        "Allowed soundClass and material values:\n"
        + "\n".join(vocab_lines)
        + f"\nAllowed weight values: [{weights_csv}]\n"
        f"Sound request: {clean_prompt}\n"
        "Return strict JSON only."
    )
    raw = vfx_model.request(config, instruction, timeout=timeout, store=store)
    if not isinstance(raw, Mapping):
        raise PlannerValidationError(tr("音效规划结果必须是 JSON 对象"))
    try:
        cid, mat, wt = sfx_classes.normalize(raw.get("soundClass"), raw.get("material"), raw.get("weight"))
    except sfx_classes.InvalidSoundSpecError as exc:
        raise PlannerValidationError(tr("音效规划返回了无效的参数：{detail}", detail=str(exc)), str(exc)) from exc
    return {"soundClass": cid, "material": mat, "weight": wt}


def plan_scene_edit(
    instruction: str,
    scene_summary: Mapping[str, Any],
    frame: int | None,
    selection_ids: Mapping[str, Any] | None = None,
    *,
    issues: Sequence[Mapping[str, Any]] | None = None,
    timeout: float = DEFAULT_PLANNER_TIMEOUT,
    mode: str = "auto",
    store: Any = None,
) -> list[dict[str, Any]]:
    """Ask the configured dialogue model to return structured scene edit patches."""
    from . import sfx_classes, vfx_direction, vfx_model

    clean_instruction = str(instruction or "").strip()
    issue_list = [dict(i) for i in (issues or []) if isinstance(i, Mapping)]
    if not clean_instruction and not issue_list:
        raise PlannerValidationError(tr("请提供场景修改指令或结构化检查问题"))
    if clean_instruction:
        clean_instruction = validate_prompt(clean_instruction)
    vfx_direction.require_model(mode)
    config = vfx_model.active(store)

    vocab_lines = []
    for cid, spec in sfx_classes.SOUND_CLASSES.items():
        mats = ", ".join(spec["materials"]) if spec["materials"] else "(none; use empty string \"\")"
        vocab_lines.append(f"  - {cid}: materials=[{mats}]")
    weights_csv = ", ".join(sfx_classes.WEIGHTS)
    prompt_text = (
        "You are a 3D scene director planner converting an edit request into structured scene patches.\n"
        "Do not use tools, files, or external resources. Return strict JSON only with no markdown or extra text.\n"
        "Output schema:\n"
        "{\"patches\": [\n"
        "  {\"targetId\": \"<row id from scene_summary>\", \"field\": \"startFrame|scale|intensity|color|playbackSpeed|volume|muted\", "
        "\"op\": \"set|scale|shift\", \"value\": <number|string|boolean>},\n"
        "  {\"addSound\": {\"soundClass\": \"<class>\", \"material\": \"<material or ''>\", \"weight\": \"<weight>\", "
        "\"name\": \"<short name>\", \"frame\": <integer frame>}}\n"
        "]}\n"
        "Field rules:\n"
        "- VFX rows support: startFrame (int, set/shift), scale (0.05..10, set/scale/shift), "
        "intensity (0..2, set/scale/shift), color (#rrggbb, set).\n"
        "- Actor rows support: startFrame (int, set/shift), playbackSpeed (0.1..4, set/scale/shift).\n"
        "- Audio rows support: startFrame (int, set/shift), volume (0..1.5, set/scale/shift), muted (bool, set).\n"
        "- Only target IDs that exist in scene_summary. For addSound, use these sound enums:\n"
        + "\n".join(vocab_lines)
        + f"\n  - weights: [{weights_csv}]\n"
        + f"Scene summary:\n{json.dumps(dict(scene_summary), ensure_ascii=False)}\n"
        + f"Target frame (null means whole scene): {json.dumps(frame)}\n"
        + f"Explicit selection IDs: {json.dumps(dict(selection_ids or {}), ensure_ascii=False)}\n"
        + (f"Structured review issues:\n{json.dumps(issue_list, ensure_ascii=False)}\n" if issue_list else "")
        + (f"User instruction: {clean_instruction}\n" if clean_instruction else "")
        + "Return strict JSON only."
    )
    raw = vfx_model.request(config, prompt_text, timeout=timeout, store=store)
    if not isinstance(raw, Mapping):
        raise PlannerValidationError(tr("场景修改规划结果必须是 JSON 对象"))
    patches = raw.get("patches")
    if not isinstance(patches, list) or not patches or any(not isinstance(p, Mapping) for p in patches):
        raise PlannerValidationError(tr("场景修改规划结果缺少有效的 patches 列表"))
    return [dict(p) for p in patches]
