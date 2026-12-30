"""The isolated Chromium for rendering, and the separate login browser for Google Flow."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

from . import run_program
from .const import const, took_too_long
from .i18n import tr
from .workflow import procs


class BrowserMissing(Exception):
    """Its text is for people."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message if message is not None else tr("没有找到独立 Chromium"))


@lru_cache(maxsize=1)
def _manifest(path: Path) -> dict | None:
    if not path.is_file():
        return None
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not spec["files"] or spec["executable"] not in spec["files"] or spec["size"] <= 0:
        raise BrowserMissing(tr("轻量版渲染组件清单不完整，请修复安装。"))
    return spec


def lite_spec() -> dict | None:
    if not getattr(sys, "frozen", False):
        return None
    return _manifest(Path(sys._MEIPASS) / "chromium-lite.json")


def _cache_home() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")


def _verify(folder: Path, spec: dict) -> Path:
    root = folder.resolve()
    for relative, digest in spec["files"].items():
        procs.check_stop()
        file = (root / relative).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            raise BrowserMissing(tr("独立 Chromium 文件缺失，请检查缓存目录 {folder}", folder=str(root)))
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise BrowserMissing(tr("独立 Chromium 文件校验失败，请检查缓存目录 {folder}", folder=str(root)))
    return root / spec["executable"]


def _download(where: Path, spec: dict, seconds: float) -> None:
    from playwright._impl._driver import compute_driver_executable, get_driver_env
    from .storage import need_room

    need_room(where, 2 * spec["size"])
    procs.log(tr("轻量版正在下载独立 Chromium，校验后会复用。"))
    env = get_driver_env()
    env.update(PLAYWRIGHT_BROWSERS_PATH=str(where), TMPDIR=str(where), TEMP=str(where), TMP=str(where))
    code, _, _, late = run_program.run(
        [*compute_driver_executable(), "install", "chromium", "--no-shell"], cwd=where, env=env, timeout=seconds)
    if late:
        raise BrowserMissing(took_too_long("wait.rendererDownload", seconds))
    if code:
        raise BrowserMissing(tr("轻量版下载独立 Chromium 失败（退出码 {code}）。请检查网络后重试，或使用完整版。", code=code))


_ready: Path | None = None
_preparing = threading.Lock()


def _install(spec: dict, cache: Path) -> Path:
    from . import shared_files

    directory = cache / "AssetStudio" / "Chromium"
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / spec["revision"]
    seconds = const("wait.rendererDownload")
    deadline = time.monotonic() + seconds
    while (lease := shared_files.lease(directory)) is None:
        procs.check_stop()
        if time.monotonic() >= deadline:
            raise BrowserMissing(took_too_long("wait.rendererDownload", seconds))
        time.sleep(0.25)
    try:
        if final.exists():
            return _verify(final, spec)
        with tempfile.TemporaryDirectory(dir=directory, prefix=".install-", ignore_cleanup_errors=True) as temp:
            pending = Path(temp)
            _download(pending, spec, seconds)
            revision = pending / spec["revision"]
            _verify(revision, spec)
            procs.check_stop()
            revision.rename(final)
        procs.log(tr("独立 Chromium 已通过校验，可以离线渲染。"))
        return final / spec["executable"]
    finally:
        lease.close()


def prepare_renderer(*, render=True) -> Path | None:
    """Prepare the Lite runtime before the render deadline starts. The full edition never downloads."""
    global _ready
    if render and "ASSET_STUDIO_BROWSER" in os.environ:
        return None
    spec = lite_spec()
    if spec is None:
        return None
    with procs.turn(_preparing):
        if _ready is None or not _ready.is_file():
            try:
                _ready = _install(spec, _cache_home())
            except OSError as exc:
                raise BrowserMissing(tr("无法安装独立 Chromium：{reason}", reason=str(exc))) from exc
        return _ready


def chromium(driver=None, *, render=True) -> Path:
    """Resolve just the renderer for the active Playwright. Never search the OS browser list."""
    # A renderer override must never receive a login profile.
    own = os.environ.get("ASSET_STUDIO_BROWSER") if render else None
    if own is None:
        own = prepare_renderer(render=render)
    if own is None and driver is None:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as active:
            return chromium(active, render=render)
    program = Path(own if own is not None else driver.chromium.executable_path)
    real = program.resolve()
    for path in (program, real):
        if path.name.casefold() in ("msedge", "msedge.exe", "microsoft edge", "microsoft-edge", "microsoft-edge-stable"):
            raise BrowserMissing(tr("后台渲染不使用 Edge。请将 ASSET_STUDIO_BROWSER 指向独立 Chromium，或移除此设置。"))
    if not real.is_file():
        if own is not None:
            raise BrowserMissing(tr("ASSET_STUDIO_BROWSER 指定的 Chromium 不存在，请检查程序路径。"))
        if getattr(sys, "frozen", False):
            raise BrowserMissing(tr("缺少独立 Chromium 渲染组件，请修复安装。"))
        raise BrowserMissing(tr("缺少独立 Chromium，请在项目的 Python 环境中运行 python -m playwright install chromium --no-shell"))
    return real


def find(driver=None) -> tuple[str, Path]:
    """Separate Google Flow login profile. Keep an existing Chrome installation usable.
    Without it both the login and the background visit use the same standalone Chromium."""
    if sys.platform == "win32":
        for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
            if os.environ.get(k) and (exe := Path(os.environ[k]) / "Google/Chrome/Application/chrome.exe").is_file():
                return "chrome", exe
    elif sys.platform == "darwin":
        for base in (Path("/Applications"), Path.home() / "Applications"):
            exe = base / "Google Chrome.app/Contents/MacOS/Google Chrome"
            if exe.is_file():
                return "chrome", exe
    else:
        for name in ("google-chrome", "google-chrome-stable"):
            if exe := shutil.which(name):
                return "chrome", Path(exe)
    return "chromium", chromium(driver, render=False)
