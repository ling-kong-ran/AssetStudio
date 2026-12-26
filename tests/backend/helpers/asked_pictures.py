"""What the task of a request says about its pictures."""
from __future__ import annotations

from typing import Any


def marks(task: dict[str, Any]) -> list[str]:
    """What the pictures of a task show, one after the other, also those that share a sheet."""
    return [label for shows in task.get("pictures", {}).values() for label in ([shows] if isinstance(shows, str) else shows)]
