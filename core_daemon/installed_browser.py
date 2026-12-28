"""The isolated Chromium for rendering, and the separate login browser for Google Flow."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from .i18n import tr


class BrowserMissing(Exception):
    """Its text is for people."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message if message is not None else tr("没有找到独立 Chromium"))


def chromium(driver=None, *, render=True) -> Path:
    """Resolve just the renderer for the active Playwright. Never search the OS browser list."""
    # A renderer override must never receive a login profile.
    own = os.environ.get("ASSET_STUDIO_BROWSER") if render else None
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
