"""Which touch-up records the current model of a run was built with, kept next to its files.

The stored records say what the person wants now. Undoing an applied record, or starting another run from the finished
model, needs to know what is already baked in, and which file the records were applied to.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

_CONTENT = ("tool", "target", "params", "strokes", "layerPath")


def write(folder: Path, name: str, ops: list[dict[str, Any]], *, base: Path | None = None) -> str:
    path = Path(folder) / f"{name}.json"
    path.write_text(json.dumps({"edits": ops, "base": str(base) if base else None}, ensure_ascii=False),
                    encoding="utf-8")
    return str(path)


def _read(path: Any) -> dict[str, Any] | None:
    if not path or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def base_model(assembly: Mapping[str, Any]) -> str | None:
    """The assembly before its touch-up, when one is baked into the current model."""
    base = (_read(assembly.get("appliedEdits")) or {}).get("base")
    return base if base and Path(base).is_file() else None


def applied(assembly: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """The records in the current model; None for a model made before they were kept."""
    joined = _read(assembly.get("appliedEdits"))
    if joined is None:
        return None
    return joined["edits"] + (_read(assembly.get("appliedJoints")) or {"edits": []})["edits"]


def _content(ops: list[dict[str, Any]], *, joints: bool) -> list[dict[str, Any]]:
    return [{key: op.get(key) for key in _CONTENT} for op in ops if (op.get("tool") == "joint") == joints]


def rerun_from(assembly: Mapping[str, Any], enabled: list[dict[str, Any]], fallback) -> str | None:
    """The earliest node whose result differs from the enabled records, or None when the model already has them."""
    done = applied(assembly)
    if done is None:
        return fallback(enabled)
    if _content(done, joints=False) != _content(enabled, joints=False):
        return "join"
    return "iface" if _content(done, joints=True) != _content(enabled, joints=True) else None
