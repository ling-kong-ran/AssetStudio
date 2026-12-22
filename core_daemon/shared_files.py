"""Small files that several threads or programs read and replace.

On Windows a file cannot be replaced while someone reads it, nor opened at the moment it is replaced, and a virus scanner may
hold it as well. Each lasts for milliseconds, so it is tried again for a moment; the last failure goes to the caller.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

# Seconds before each further attempt, 0.6 in all.
WAITS = (0.01, 0.02, 0.04, 0.08, 0.15, 0.3)


def replace(source: Path, target: Path) -> None:
    for wait in WAITS:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            time.sleep(wait)
    os.replace(source, target)
