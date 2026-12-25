"""The limits of the app: how large, how long, how much. All stand in `data/const.json`, and nowhere else.

An entry says what it limits, its unit, and why there has to be a limit: a service's or a format's own, memory, disk, money,
or something that would never end. Without such a reason there is none. A person can change them in Settings > Limits; what
they changed lies in their library, and `const()` answers with it from the next call on. So ask where the limit is applied,
never once when a module loads.

An entry with `"fixed": true` has to agree with something outside this app: it is shown, and cannot be changed. `least` and
`most` are there when the program does not work beyond them.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import shared_files
from .i18n import tc, tr

GROUPS: dict[str, dict[str, Any]] = json.loads((Path(__file__).parent / "data" / "const.json").read_text(encoding="utf-8"))
ENTRIES: dict[str, dict[str, Any]] = {f"{group}.{key}": entry for group, about in GROUPS.items() for key, entry in about["limits"].items()}
_WORTH = {"MB": 1 << 20, "GB": 1 << 30, "分钟": 60}  # `const()` answers in bytes and seconds
_WHOLE = {"次", "张", "个", "条", "种", "面", "像素"}  # there is no half of these

_lock = threading.Lock()
_mine: Path | None = None
_read: tuple[tuple[int, int] | None, dict[str, int | float]] = (None, {})


def _entry(name: str) -> dict[str, Any]:
    if name not in ENTRIES:
        raise KeyError(f"{name} is not in core_daemon/data/const.json")
    return ENTRIES[name]


def use(library: Path) -> None:
    """From now on the limits are the ones of the person whose library this is."""
    global _mine, _read
    with _lock:
        _mine, _read = library / "limits.json", (None, {})


def file() -> Path | None:
    return _mine


def whole(name: str) -> bool:
    return _entry(name)["unit"] in _WHOLE


def fits(name: str, value: Any) -> bool:
    """Whether an entry can have this value: above zero, whole where a part makes no sense, and within what the program can do."""
    entry = _entry(name)
    return (type(value) in ((int,) if whole(name) else (int, float)) and math.isfinite(value) and value > 0
            and entry.get("least", value) <= value <= entry.get("most", value))


def changed() -> dict[str, int | float]:
    """What the person changed. Raises OSError or ValueError when their file cannot be read."""
    global _read
    if _mine is None:
        return {}
    try:
        stat = _mine.stat()
    except FileNotFoundError:
        return {}
    stamp = (stat.st_mtime_ns, stat.st_size)
    with _lock:
        if _read[0] == stamp:
            return _read[1]
        found = json.loads(shared_files.read_text(_mine))
        if not isinstance(found, dict):
            raise ValueError("expected a JSON object")
        found = {name: value for name, value in found.items() if name in ENTRIES and not ENTRIES[name].get("fixed")}  # others are gone by now
        for name, value in found.items():
            if not fits(name, value):
                raise ValueError(f"{name}: {value!r}")
        _read = (stamp, found)
        return found


def _value(name: str) -> int | float:
    entry = _entry(name)
    try:
        return changed().get(name, entry["value"])
    except (OSError, ValueError) as exc:  # Settings > Limits says so, and saving there repairs it
        from . import damaged_files

        damaged_files.skipped(SimpleNamespace(root=_mine.parent), _mine, exc)
        return entry["value"]


def const(name: str) -> int | float:
    """The limit called `group.name`: bytes, seconds, pixels or a count."""
    return _value(name) * _WORTH.get(_entry(name)["unit"], 1)


def time_for(name: str, *files: Path) -> float:
    """The time `name` allows, and more for work on big files: three seconds for every MB. One that is not there adds none; whoever
    reads it says so."""
    return const(name) + 3 * sum(Path(file).stat().st_size for file in files if Path(file).is_file()) / 2**20


def shown(name: str) -> str:
    """What a person finds the limit under in the settings, for the message of the work that ran into it."""
    return tc(_entry(name)["name"])


def took_too_long(name: str, seconds: float) -> str:
    """What to say about work that was stopped after the `seconds` that the limit `name` gave it."""
    return tr("超过 {minutes} 分钟没有完成。可以在「设置 → 运行限制」里把「{limit}」改长", minutes=f"{seconds / 60:.3g}", limit=shown(name))
