"""The Edge or Chrome of this computer. The app brings no browser of its own."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from .i18n import tr


class BrowserMissing(Exception):
    """Its text is for people."""

    def __init__(self) -> None:
        super().__init__(tr("没有找到 Edge 或 Chrome，请先安装其中一个"))


def find() -> tuple[str, Path]:
    """Its name for Playwright and its program."""
    if sys.platform == "win32":
        for name, suffix in (
            ("msedge", "Microsoft/Edge/Application/msedge.exe"),
            ("chrome", "Google/Chrome/Application/chrome.exe"),
        ):
            for k in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
                if os.environ.get(k) and (exe := Path(os.environ[k]) / suffix).is_file():
                    return name, exe
    elif sys.platform == "darwin":
        for channel, app in (("chrome", "Google Chrome"), ("msedge", "Microsoft Edge")):
            for base in (Path("/Applications"), Path.home() / "Applications"):
                exe = base / f"{app}.app/Contents/MacOS/{app}"
                if exe.is_file():
                    return channel, exe
    else:
        for channel, name in (("chrome", "google-chrome"), ("chrome", "google-chrome-stable"),
                              ("msedge", "microsoft-edge"), ("msedge", "microsoft-edge-stable")):
            if exe := shutil.which(name):
                return channel, Path(exe)
    raise BrowserMissing
