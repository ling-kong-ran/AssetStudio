"""The one place that starts Blender in the background: finding it, the command line, its environment and its errors.

Callers import the module and call `blender.run(...)`, so a test replaces one function. Opening Blender's window
(`publish.launch_editor_gui`) and asking a build for its version (`editors`) are not background work and stay there.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import signal
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from . import const, run_program
from .editors import discover_editor
from .i18n import tr
from .store import ProductionError
from .workflow import procs

logger = logging.getLogger(__name__)

RESULT_PREFIX = "ASTUDIO_RESULT "
KEPT_OUTPUT_BYTES = run_program.MAX_OUTPUT_BYTES  # of each stream, its end: the result comes last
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
    """Ended at its time limit."""

    status = 504


class Crashed(BlenderError):
    """Ended in a way its script did not choose (`_crashed`), and so did the second start."""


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


def run(
    script: Path,
    args: Sequence[str | Path],
    *,
    cwd: Path,
    what: str,
    writes: Sequence[Path] = (),
    changes: Sequence[Path] = (),
    limit: str = "wait.blender",
    reads: Sequence[Path] = (),
    timeout: float | None = None,
    store: Any = None,
    private: bool = False,
) -> str:
    """Run a script file in a background Blender and return what it printed; anything but success is a BlenderError.

    `what` names the action in the user's words and starts the message of a run that failed. `writes` are the files the
    script has to leave: an operator that gives up leaves none and still ends without an error. What lies there before is
    removed, it would be taken for the result. `changes` are the files the script changes in place: when it does not
    succeed they are as before. Blender's temporary files go into a scratch folder inside `cwd`, which is removed afterwards.

    `private`: what the script prints is nobody's business. It is not returned, and stands neither in the error nor in the log.

    `limit` is the entry of the limits (`const.py`) that says how long it may take, and with big files in `reads` it may take
    longer. The message of a run that took too long names that entry. `timeout`, in seconds, is for a time that is not one of the
    app: a script of a workflow package comes with its own.

    A Blender that crashed is started once more, with the whole time; only what is not in `writes` or `changes` can still lie there
    from the first start. In a workflow a stop of the run ends Blender: `workflow.types.Cancelled`.
    """
    script = Path(script).absolute()
    if not script.is_file():
        raise BlenderError(tr("缺少 Blender 桥接脚本：{script_name}", script_name=script.name))
    program = executable(store)
    seconds = const.time_for(limit, *reads) if timeout is None else timeout

    def start() -> str:
        with _as_before_unless_done(changes, Path(cwd)), procs.span("blender"):
            return _start(program, script, [str(arg) for arg in args], cwd=Path(cwd), what=what, writes=writes, timeout=seconds,
                          limit=limit if timeout is None else None, private=private)

    try:
        return start()
    except Crashed:
        logger.warning("Starting Blender once more (%s)", what)
        procs.log(tr("{what}：Blender 意外退出，再启动一次", what=what))
    with procs.span("retry"):
        return start()


@contextlib.contextmanager
def _as_before_unless_done(files: Sequence[Path], folder: Path) -> Iterator[None]:
    if not files:
        yield
        return
    with tempfile.TemporaryDirectory(dir=folder.absolute(), prefix="as-c-", ignore_cleanup_errors=True) as kept:
        copies = [(file, Path(kept) / str(at)) for at, file in enumerate(files)]
        for file, copy in copies:
            if file.is_file():
                shutil.copy2(file, copy)
        try:
            yield
        except BaseException:
            for file, copy in copies:
                if copy.is_file():
                    shutil.copy2(copy, file)
                else:
                    file.unlink(missing_ok=True)
            raise


def _start(program: Path, script: Path, argv: list[str], *, cwd: Path, what: str, writes: Sequence[Path], timeout: float,
           limit: str | None, private: bool) -> str:
    try:
        for path in writes:
            path.unlink(missing_ok=True)
    except OSError as exc:
        raise BlenderError(tr("{what}失败：{reason}", what=what, reason=exc)) from exc
    # Windows can keep a file of the scene open for a moment after Blender is done; that must not hide the result.
    with tempfile.TemporaryDirectory(dir=cwd.absolute(), prefix="as-b-", ignore_cleanup_errors=True) as folder:
        scratch = Path(folder)
        if sum(map(len, argv)) > MAX_ARGS_CHARS:
            args_file = scratch / "args.json"
            args_file.write_text(json.dumps([str(script), *argv], ensure_ascii=False), encoding="utf-8")
            script, argv = _ARGS_FILE_SCRIPT, [str(args_file)]
        command = [str(program), "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                   "--python", str(script), "--", *argv]
        try:
            code, out, err, timed_out = run_program.run(
                command, cwd=cwd, timeout=timeout, env=environment(scratch=scratch), max_output_bytes=0 if private else KEPT_OUTPUT_BYTES,
            )
        except OSError as exc:
            raise NotInstalled(tr("启动 Blender 进程失败，请检查安装路径"), str(exc)) from exc
    # Blender's closing line says only that the script failed, and stands after the exception that says why.
    # Python inside Blender ends its lines the way Windows does.
    output, errors = (run_program.text(stream).replace("\r\n", "\n") for stream in (out, err))
    errors = re.sub(r"(?m)^Error: script failed, file: .*$", "", errors).rstrip()
    missing = [path.name for path in writes if not path.is_file() or path.stat().st_size == 0]
    if code == 0 and not timed_out and not missing:
        return output
    log = f"{output[-_LOG_CHARS:]}\n{errors[-_LOG_CHARS:]}".strip()
    if timed_out:
        minutes = f"{timeout / 60:.3g}"
        message = (tr("{what}超时：{minutes} 分钟内没有做完，请降低复杂度后重试", what=what, minutes=minutes) if limit is None else
                   tr("{what}超时：{minutes} 分钟内没有做完，可以在「设置 → 运行限制」里把「{limit}」改长，或降低复杂度，再重试",
                      what=what, minutes=minutes, limit=const.shown(limit)))
        error = TimedOut(message, f"{message}\n{log}".strip())
    else:
        reported = _reported(output) or {}
        kind = BlenderError
        if isinstance(reported.get("error"), str):
            reason, log = reported["error"], ""
        elif code:
            reason = _failure(code, errors)
            kind = Crashed if _crashed(code) else BlenderError
        else:
            said = _last_line(errors)
            reason = tr("没有生成文件 {name}", name=", ".join(missing)) + (f" ({said})" if said else "")
        error = kind(tr("{what}失败：{reason}", what=what, reason=reason), f"{reason}\n{log}".strip(), code=reported.get("code"))
    logger.warning("Blender failed (%s, exit %s): %s", what, code, error.detail)
    raise error


def run_source(
    source: str,
    config: Any,
    *,
    cwd: Path,
    what: str,
    writes: Sequence[Path] = (),
    limit: str = "wait.blender",
    reads: Sequence[Path] = (),
    timeout: float | None = None,
    store: Any = None,
) -> str:
    """`run` for a script held as text. It gets one argument, the path of a JSON file with `config`."""
    with tempfile.TemporaryDirectory(dir=Path(cwd).absolute(), prefix="as-s-", ignore_cleanup_errors=True) as folder:
        script, config_file = Path(folder) / "script.py", Path(folder) / "config.json"
        script.write_text(source, encoding="utf-8")
        config_file.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        return run(script, [config_file], cwd=cwd, what=what, writes=writes, limit=limit, reads=reads, timeout=timeout, store=store)


# For a host script that reads a scene at some of its frames. What a scene works out from the frame before, such as a
# simulation, is only right when none is left out, and Blender reports nothing when one is.
PLAY = """import math

def play(scene, frames):
    \"\"\"Each of `frames` once, in rising order, with the scene played up to it from its first frame.\"\"\"
    ahead = min(scene.frame_start, math.floor(min(frames)))
    for frame in sorted(set(frames)):
        whole = math.floor(frame)
        for number in range(ahead, whole + 1):
            scene.frame_set(number)
        ahead = max(ahead, whole + 1)
        if frame != whole:
            scene.frame_set(whole, subframe=frame - whole)
        if scene.frame_current != whole:
            raise ValueError(f"Blender cannot evaluate frame {frame}")
        yield frame
"""


_COMPOSE = """import bpy, json, sys
from pathlib import Path
job = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scope = {"__name__": "__main__", "bpy": bpy, job["variable"]: job["before"]}
# host helpers
exec(compile(job["script"], "<design>", "exec"), scope)
with Path(job["out"]).open("w", encoding="utf-8") as out:
    json.dump(scope[job["variable"]], out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
"""


def compose(script: str, *, variable: str, before: Any, what: str, store: Any,
            helpers: str = "", collect: Callable[[Path, Any], None] | None = None) -> Any:
    """Compute JSON in a clean Blender. Only the host supplies helpers and collects side files.

    The checked script is data in the job, never interpolated in the host program. The caller
    validates the returned JSON against the same format and locks as a direct design answer.
    """
    from . import script_check

    script_check.check_blender_script(script)
    with tempfile.TemporaryDirectory(prefix="as-compose-", ignore_cleanup_errors=True) as temp:
        folder = Path(temp)
        out = folder / "result.json"
        run_source(_COMPOSE.replace("# host helpers", helpers),
                   dict(script=script, variable=variable, before=before, out=str(out)),
                   cwd=folder, what=what, store=store, writes=[out])
        data = json.loads(out.read_text(encoding="utf-8"))
        if collect is not None:
            collect(folder, data)
        return data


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


def _crashed(code: int, *, windows: bool = os.name == "nt") -> bool:
    """Whether Blender ended in a way its script did not choose, when the script has reported no error.

    A script ends with 0, with 1 after an exception (`--python-exit-code`), or with a small number it gives to `sys.exit`. On Windows
    a crash can also end with the number of the signal (11), from Blender's own handler. That cannot be told from a number a script
    gave, and none of our scripts gives any but 0 and 1.
    """
    return run_program.crashed(code, windows=windows) or windows and code not in (0, 1)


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
