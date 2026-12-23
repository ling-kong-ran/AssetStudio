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
# Per stream, and up to twice as much between two cuts.
KEPT_OUTPUT_BYTES = planner.MAX_SUBPROCESS_OUTPUT_BYTES
# Windows refuses a command line above 32767 characters, and a part with many materials has a longer recipe.
MAX_ARGS_CHARS = 16_000
_ARGS_FILE_SCRIPT = Path(__file__).resolve().parent / "scripts" / "blender_args_file.py"
_TRACEBACK = "Traceback (most recent call last):"
_REASON_CHARS = 500
_LOG_CHARS = 1000


class BlenderError(ProductionError):
    """`user_message` names the action and the reason, `detail` is the reason followed by the end of Blender's log.

    `code` is what the script reported next to its error (see `result`), `status` the HTTP status of the kind.
    `str()` gives `user_message`, because most callers pass that text on to the user; an agent gets `detail`.
    """

    status = 502

    def __init__(self, user_message: str, detail: str = "", *, code: str | None = None) -> None:
        super().__init__(user_message, detail or user_message)
        self.code = code

    def __str__(self) -> str:
        return self.user_message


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
    "BLENDER_OCIO", "DRI_PRIME", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
})
# No prefix a key or token could start with, such as NVIDIA_API_KEY.
_ENV_PREFIXES = (
    "LC_", "BLENDER_USER_", "BLENDER_SYSTEM_", "LIBGL_", "MESA_", "GALLIUM_", "EGL_", "__EGL_", "__GL", "__NV", "CUDA_",
    "OPTIX_", "HIP_", "HSA_", "ROCM_", "VK_ICD_", "VK_DRIVER_", "VK_ADD_", "VK_LOADER_", "VK_LAYER_", "VK_INSTANCE_", "SDL_",
    "FONTCONFIG_", "OCIO", "OMP_", "MKL_", "OPENBLAS_",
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


class _End(bytearray):
    """The end of a stream. The result comes last, and a script that prints in a loop must not fill the memory."""

    def add(self, line: str) -> None:
        self.extend(line.encode("utf-8"))
        if len(self) > 2 * KEPT_OUTPUT_BYTES:
            del self[:-KEPT_OUTPUT_BYTES]

    def text(self) -> str:
        return self.decode("utf-8", errors="replace")


def run(
    script: Path,
    args: Sequence[str | Path],
    *,
    cwd: Path,
    what: str,
    writes: Sequence[Path] = (),
    timeout: float = TIMEOUT_SECONDS,
    store: Any = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Run a script file in a background Blender and return what it printed; anything but success is a BlenderError.

    `what` names the action in the user's words and starts the message of a run that failed. `writes` are the files the
    script has to leave: an operator that gives up leaves none and still ends without an error. Blender's temporary
    files go into a scratch folder inside `cwd`, which is removed afterwards.
    """
    script = Path(script).absolute()
    if not script.is_file():
        raise BlenderError(tr("缺少 Blender 桥接脚本：{script_name}", script_name=script.name))
    program = executable(store)
    argv = [str(arg) for arg in args]
    out, err = _End(), _End()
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
            # The runner keeps the beginning of the output, `_End` its end.
            code, _, _, timed_out = planner.run_subprocess_bounded(
                command, cwd=Path(cwd), timeout=timeout, env=environment(scratch=scratch), cancel_event=cancel_event,
                max_output_bytes=0, on_stdout_line=out.add, on_stderr_line=err.add,
            )
        except OSError as exc:
            raise NotInstalled(tr("启动 Blender 进程失败，请检查安装路径"), str(exc)) from exc
    # Blender's closing line says only that the script failed, and stands after the exception that says why.
    output, errors = out.text(), re.sub(r"(?m)^Error: script failed, file: .*$", "", err.text()).rstrip()
    missing = [path.name for path in writes if not path.is_file() or path.stat().st_size == 0]
    if code == 0 and not timed_out and not missing:
        return output
    if cancel_event is not None and cancel_event.is_set():
        raise Cancelled(tr("{what}已取消", what=what))
    log = f"{output[-_LOG_CHARS:]}\n{errors[-_LOG_CHARS:]}".strip()
    if timed_out:
        message = tr("{what}超时，请降低复杂度后重试", what=what)
        error = TimedOut(message, f"{message}\n{log}".strip())
    else:
        reported = _reported(output) or {}
        if isinstance(reported.get("error"), str):
            reason, log = reported["error"], ""
        elif code:
            reason = _failure(code, errors)
        else:
            said = _last_line(errors)
            reason = tr("没有生成文件 {name}", name=", ".join(missing)) + (f" ({said})" if said else "")
        error = BlenderError(tr("{what}失败：{reason}", what=what, reason=reason), f"{reason}\n{log}".strip(),
                             code=reported.get("code"))
    logger.warning("Blender failed (%s, exit %s): %s", what, code, error.detail)
    raise error


def run_source(
    source: str,
    config: Any,
    *,
    cwd: Path,
    what: str,
    writes: Sequence[Path] = (),
    timeout: float = TIMEOUT_SECONDS,
    store: Any = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """`run` for a script held as text. It gets one argument, the path of a JSON file with `config`."""
    with tempfile.TemporaryDirectory(dir=Path(cwd).absolute(), prefix="as-s-", ignore_cleanup_errors=True) as folder:
        script, config_file = Path(folder) / "script.py", Path(folder) / "config.json"
        script.write_text(source, encoding="utf-8")
        config_file.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        return run(script, [config_file], cwd=cwd, what=what, writes=writes, timeout=timeout, store=store,
                   cancel_event=cancel_event)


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
    said = _last_line(errors)
    if code != 1:
        # Not an end that Python chose: what was printed before, even a traceback, need not be the cause.
        name = signal.Signals(-code).name if code < 0 and -code in set(signal.Signals) else code
        return f"{tr('Blender 意外退出（{code}）', code=name)} {said}".strip()
    lines = errors.rpartition(_TRACEBACK)[2].splitlines() if _TRACEBACK in errors else []
    # The exception follows the indented frames and may run over several lines, up to Blender's blank line.
    start = next((at for at, line in enumerate(lines) if line and not line[0].isspace()), None)
    if start is not None:
        end = next((at for at in range(start, len(lines)) if not lines[at].strip()), len(lines))
        return "\n".join(lines[start:end])[:_REASON_CHARS]
    return said or tr('Blender 意外退出（{code}）', code=code)


def _last_line(errors: str) -> str:
    said = [line for line in errors.splitlines() if line.strip() and not line[0].isspace()]
    return said[-1][:_REASON_CHARS] if said else ""
