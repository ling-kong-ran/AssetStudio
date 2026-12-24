from __future__ import annotations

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
from collections import deque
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


class _End:
    """The end of a stream. A run says last how it ended and what it used up, and one that prints in a loop must not
    fill the memory."""

    def __init__(self, limit: int):
        self.limit, self.size = limit, 0
        self.pieces: deque[bytes] = deque()

    def add(self, piece: bytes) -> None:
        self.pieces.append(piece)
        self.size += len(piece)
        while self.pieces and self.size - len(self.pieces[0]) >= self.limit:
            self.size -= len(self.pieces.popleft())

    def kept(self) -> bytes:
        return b"".join(self.pieces)[-self.limit:] if self.limit else b""


# So long a program may still say a last word after `done_event`. What it used up is reported after that word.
DONE_GRACE_S = 15.0


def run_subprocess_bounded(
    cmd: Sequence[str],
    *,
    cwd: Path,
    stdin_bytes: bytes | None = None,
    timeout: float = 120.0,
    env: Mapping[str, str] | None = None,
    max_output_bytes: int = MAX_SUBPROCESS_OUTPUT_BYTES,
    stop_on_result_event: bool = False,
    done_event: threading.Event | None = None,
    on_stdout_line: Callable[[str], None] | None = None,
    on_stderr_line: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, bytes, bytes, bool]:
    """Run a program: its exit code, the last `max_output_bytes` of each stream, and whether it ran out of time.

    Once its work is done it gets a moment to exit by itself and is ended then, which is no failure (exit code 0). That it is done
    says its output (`stop_on_result_event`), or `done_event`, which is set from outside while the program still has to round off."""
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
    out, err = _End(max_output_bytes), _End(max_output_bytes)
    reader_errors: list[BaseException] = []
    reader_errors_lock = threading.Lock()
    result_seen = threading.Event()

    def _record_reader_error(exc: BaseException) -> None:
        with reader_errors_lock:
            reader_errors.append(exc)

    def _read_stdout() -> None:
        assert proc.stdout is not None
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                out.add(line)
                decoded: str | None = None
                if on_stdout_line is not None:
                    decoded = line.decode("utf-8", errors="replace")
                    try:
                        on_stdout_line(decoded)
                    except Exception as exc:
                        _record_reader_error(exc)
                        break
                if stop_on_result_event and b"result" in line:
                    try:
                        obj = json.loads(decoded if decoded is not None else line.decode("utf-8", errors="replace"))
                        if isinstance(obj, dict) and obj.get("event") == "result":
                            result_seen.set()
                    except ValueError:
                        pass
        except (OSError, ValueError):
            pass
        except Exception as exc:
            _record_reader_error(exc)
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    def _read_stderr() -> None:
        assert proc.stderr is not None
        try:
            while True:
                # `read1` hands over what is there. `read` would wait for more from a program that outlives this one.
                chunk = proc.stderr.readline() if on_stderr_line is not None else proc.stderr.read1(8192)
                if not chunk:
                    break
                err.add(chunk)
                if on_stderr_line is not None:
                    try:
                        on_stderr_line(chunk.decode("utf-8", errors="replace"))
                    except Exception as exc:
                        _record_reader_error(exc)
                        break
        except (OSError, ValueError):
            pass
        except Exception as exc:
            _record_reader_error(exc)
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
    timed_out = finished = False
    ends_at: float | None = None
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                kill_process_tree(proc)
                break
            now = time.monotonic()
            if ends_at is None:
                if result_seen.is_set():
                    ends_at = min(deadline, now + 2.0)
                elif done_event is not None and done_event.is_set():
                    ends_at = min(deadline, now + DONE_GRACE_S)
            if ends_at is not None and now >= ends_at:
                finished = True
                kill_process_tree(proc)
                break
            if now >= deadline:
                timed_out = True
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

    if reader_errors:
        raise reader_errors[0]

    exit_code = 0 if finished else proc.returncode if proc.returncode is not None else -1
    return (exit_code, out.kept(), err.kept(), timed_out)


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
    with tempfile.TemporaryDirectory(prefix="assetstudio_agy_probe_") as tmp_dir:
        rc, out, err, timed_out = run_subprocess_bounded(
            [str(agy_exe), "--help"],
            cwd=Path(tmp_dir),
            stdin_bytes=None,
            timeout=10.0,
            env=_build_isolated_env(),
            max_output_bytes=256 * 1024,
        )
        if timed_out:
            raise PlannerUnavailableError(
                tr("检测本地 AGY CLI 沙箱支持超时"),
                "AGY CLI --help timed out while probing sandbox support",
            )
        if rc in (0, 1, 2):
            help_text = (out + b"\n" + err).decode("utf-8", errors="replace")
            supported = bool(SANDBOX_FLAG_RE.search(help_text))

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

    # A library label only: when the model leaves it out the clip is shown as uncategorised.
    category = raw.get("motionCategory")
    if category is not None and category not in MOTION_CATEGORIES:
        raise PlannerValidationError(tr("动作分类无效，应为 {allowed} 之一", allowed=", ".join(MOTION_CATEGORIES)))
    plan_name = sanitize_name(raw.get("name"), fallback_name, max_len=60)
    return {
        "name": plan_name,
        "motionCategory": category,
        "fps": fps,
        "duration": duration,
        "poses": deduped,
    }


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


def plan_sound(
    prompt: str,
    *,
    timeout: float = DEFAULT_PLANNER_TIMEOUT,
    mode: str = "auto",
    store: Any = None,
) -> dict[str, str]:
    """Ask the configured dialogue model to map a free-text sound description to (soundClass, material, weight)."""
    from . import sfx_classes, vfx_model

    clean_prompt = validate_prompt(prompt)
    vfx_model.require_model(mode)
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
    from . import sfx_classes, vfx_model

    clean_instruction = str(instruction or "").strip()
    issue_list = [dict(i) for i in (issues or []) if isinstance(i, Mapping)]
    if not clean_instruction and not issue_list:
        raise PlannerValidationError(tr("请提供场景修改指令或结构化检查问题"))
    if clean_instruction:
        clean_instruction = validate_prompt(clean_instruction)
    vfx_model.require_model(mode)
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
        "  {\"targetId\": \"<row id from scene_summary>\", \"field\": \"startFrame|scale|intensity|color|speed|volume|muted\", "
        "\"op\": \"set|scale|shift\", \"value\": <number|string|boolean>},\n"
        "  {\"addSound\": {\"soundClass\": \"<class>\", \"material\": \"<material or ''>\", \"weight\": \"<weight>\", "
        "\"name\": \"<short name>\", \"frame\": <integer frame>}}\n"
        "]}\n"
        "Field rules:\n"
        "- VFX rows support: startFrame (int, set/shift), scale (0.05..10, set/scale/shift), "
        "intensity (0..2, set/scale/shift), color (#rrggbb, set).\n"
        "- Actor rows support: startFrame (int, set/shift), speed (0.1..4, set/scale/shift).\n"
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
