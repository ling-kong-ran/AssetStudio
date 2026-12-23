"""The one place that starts Blender in the background: finding it, the command line, its environment and its errors.

Callers import the module and call `blender.run(...)`, so a test replaces one function. Opening Blender's window
(`publish.launch_editor_gui`) and asking a build for its version (`editors`) are not background work and stay there.
"""
from __future__ import annotations

import json
import logging
import os
import re
import signal
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import planner
from .editors import discover_editor
from .i18n import tr
from .store import ProductionError

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = float(os.environ.get("ASSET_STUDIO_BLENDER_TIMEOUT") or 300)
RESULT_PREFIX = "ASTUDIO_RESULT "
# Windows refuses a command line above 32767 characters, and a part with many materials has a longer recipe.
MAX_ARGS_CHARS = 16_000
_ARGS_FILE_SCRIPT = Path(__file__).resolve().parent / "scripts" / "blender_args_file.py"
_TRACEBACK = "Traceback (most recent call last):"
_REASON_CHARS = 500


class BlenderError(ProductionError):
    """`user_message` names the action and the reason, `detail` is the reason followed by the end of Blender's log.

    `code` is what the script reported next to its error (see `result`), `status` the HTTP status of the kind.
    """

    status = 502

    def __init__(self, user_message: str, detail: str = "", *, code: str | None = None) -> None:
        super().__init__(user_message, detail)
        self.code = code


class NotInstalled(BlenderError):
    """No Blender to start: none found, or the found file does not run."""

    status = 503

    def __init__(self, user_message: str, detail: str = "") -> None:
        super().__init__(user_message, detail, code="EDITOR_NOT_FOUND")


class TimedOut(BlenderError):
    """Ended at the caller's time limit."""

    status = 504


class Cancelled(BlenderError):
    """Ended because the caller's cancel event was set."""


def executable(store: Any = None) -> Path:
    info = discover_editor("blender", store=store)
    if not info["path"]:
        raise NotInstalled(info["detail"])
    return Path(info["path"])


# What Blender needs from the daemon's environment to find its files, a display or GPU and the system
# fonts. Everything else (API keys, tokens, provider settings, proxies, the MCP connection) stays out:
# Blender runs Python the agent wrote.
_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TZ", "TMPDIR", "TMP", "TEMP", "DISPLAY", "WAYLAND_DISPLAY",
    "XAUTHORITY", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_SESSION_TYPE",
    "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "APPDATA", "LOCALAPPDATA",
    "USERPROFILE", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "OS", "HOMEDRIVE", "HOMEPATH", "COMPUTERNAME", "SHELL", "TERM",
})
_ENV_PREFIXES = (
    "LC_", "BLENDER", "LIBGL_", "MESA_", "__GL", "__NV", "NVIDIA_", "CUDA_", "OPTIX_", "HIP_", "ROCM_", "VK_",
    "SDL_", "FONTCONFIG_", "OCIO", "OMP_", "MKL_", "OPENBLAS_", "STUDIO_",
)


def environment(base: Mapping[str, str] | None = None, *, scratch: Path | None = None) -> dict[str, str]:
    """Isolate Blender from credentials and keep temporary scenes on the job's volume."""
    source = os.environ if base is None else base
    env = {
        k: v for k, v in source.items()
        if k in _ENV_EXACT or k.upper() in _ENV_EXACT or k.startswith(_ENV_PREFIXES)
    }
    if scratch is not None:
        # Windows environment variable names are case-insensitive.
        keys = ("TEMP", "TMP", "TMPDIR")
        env = {k: v for k, v in env.items() if k.upper() not in keys}
        env.update(dict.fromkeys(keys, str(scratch.resolve())))
    return env


def run(
    script: Path,
    args: Sequence[str | Path],
    *,
    cwd: Path,
    what: str,
    timeout: float = TIMEOUT_SECONDS,
    store: Any = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Run a script file in a background Blender and return what it printed; anything but success is a BlenderError.

    `what` names the action in the user's words and starts every message. Blender's temporary files go into a scratch
    folder inside `cwd`, which is removed afterwards. Only the caller knows which files the script had to write: it
    checks them with `written`.
    """
    script = Path(script).absolute()
    if not script.is_file():
        raise BlenderError(tr("缺少 Blender 桥接脚本：{script_name}", script_name=script.name))
    program = executable(store)
    argv = [str(arg) for arg in args]
    out: list[str] = []
    err: list[str] = []
    # Windows can keep a file of the scene open for a moment after Blender is done; that must not hide the result.
    with tempfile.TemporaryDirectory(dir=Path(cwd).absolute(), prefix="as-b-", ignore_cleanup_errors=True) as folder:
        scratch = Path(folder)
        if sum(map(len, argv)) > MAX_ARGS_CHARS:
            args_file = scratch / "args.json"
            args_file.write_text(json.dumps([str(script), *argv], ensure_ascii=False), encoding="utf-8")
            script, argv = _ARGS_FILE_SCRIPT, [str(args_file)]
        command = [str(program), "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                   "--python", str(script), "--", *argv]
        try:
            # Line by line: the output kept by the runner ends at a size limit, and the result comes last.
            code, _, _, timed_out = planner.run_subprocess_bounded(
                command, cwd=Path(cwd), timeout=timeout, env=environment(scratch=scratch), cancel_event=cancel_event,
                on_stdout_line=out.append, on_stderr_line=err.append,
            )
        except OSError as exc:
            raise NotInstalled(tr("启动 Blender 进程失败，请检查安装路径"), str(exc)) from exc
    # Blender's closing line says only that the script failed, and stands after the exception that says why.
    output, errors = "".join(out), re.sub(r"(?m)^Error: script failed, file: .*$", "", "".join(err)).rstrip()
    if timed_out:
        raise TimedOut(tr("{what}超时，请降低复杂度后重试", what=what))
    if code == 0:
        return output
    if cancel_event is not None and cancel_event.is_set():
        raise Cancelled(tr("{what}已取消", what=what))
    reported = _reported(output) or {}
    if isinstance(reported.get("error"), str):
        reason, log = reported["error"], ""
    else:
        reason, log = _failure(code, errors), f"{output[-300:]}\n{errors[-1000:]}".strip()
    logger.warning("Blender failed (%s, exit %s): %s\n%s", what, code, reason, log)
    raise BlenderError(tr("{what}失败：{reason}", what=what, reason=reason), f"{reason}\n{log}".strip(),
                       code=reported.get("code"))


def run_source(
    source: str,
    config: Any,
    *,
    cwd: Path,
    what: str,
    timeout: float = TIMEOUT_SECONDS,
    store: Any = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """`run` for a script held as text. It gets one argument, the path of a JSON file with `config`."""
    with tempfile.TemporaryDirectory(dir=Path(cwd).absolute(), prefix="as-s-", ignore_cleanup_errors=True) as folder:
        script, config_file = Path(folder) / "script.py", Path(folder) / "config.json"
        script.write_text(source, encoding="utf-8")
        config_file.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        return run(script, [config_file], cwd=cwd, what=what, timeout=timeout, store=store, cancel_event=cancel_event)


def written(path: Path, *, what: str) -> Path:
    """`path` when the script wrote it. An operator that gives up leaves no file and no error behind."""
    if not path.is_file() or path.stat().st_size == 0:
        raise BlenderError(tr("{what}失败：{reason}", what=what, reason=tr("没有生成文件 {name}", name=path.name)))
    return path


def result(output: str) -> dict[str, Any]:
    """The object a script handed back in its last `ASTUDIO_RESULT {...}` line, the only way to do so on its output."""
    reported = _reported(output)
    if reported is None:
        message = tr("Blender 脚本没有返回可用的结果")
        raise BlenderError(message, f"{message}\n{output[-600:]}".strip())
    return reported


def _reported(output: str) -> dict[str, Any] | None:
    # Not splitlines(): it also breaks at characters such as U+2028, which JSON may hold unescaped.
    line = next((line for line in reversed(output.split("\n")) if line.startswith(RESULT_PREFIX)), None)
    if line is None:
        return None
    try:
        value = json.loads(line.removeprefix(RESULT_PREFIX))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _failure(code: int, errors: str) -> str:
    """The reason, in one line or the few of a long message."""
    lines = errors.rpartition(_TRACEBACK)[2].splitlines() if _TRACEBACK in errors else []
    # The exception follows the indented frames and may run over several lines, up to Blender's blank line.
    start = next((at for at, line in enumerate(lines) if line and not line[0].isspace()), None)
    if start is not None:
        end = next((at for at in range(start, len(lines)) if not lines[at].strip()), len(lines))
        return "\n".join(lines[start:end])[:_REASON_CHARS]
    said = [line for line in errors.splitlines() if line.strip() and not line[0].isspace()]
    last = said[-1][:_REASON_CHARS] if said else ""
    if code == 1 and last:  # the exit code of a script that stopped itself, or that Python could not read
        return last
    name = signal.Signals(-code).name if code < 0 and -code in set(signal.Signals) else code
    return f"{tr('Blender 意外退出（{code}）', code=name)} {last}".strip()
