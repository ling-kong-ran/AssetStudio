"""A folder that leads somewhere else, for the tests of what must not follow it."""
from __future__ import annotations

import os
from pathlib import Path


def link_folder(link: Path, target: Path) -> Path:
    """`link` becomes a way into `target`. On Windows a junction: any account can make one, a symbolic link needs a
    privilege most accounts do not have."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
    return link
