"""Pictures in a review request, as paths the run's file route can serve.

A node puts a picture into its request as a disk path (`imagePath`), a path relative to the run tree's folder, or an
`imageUrl` that is already a daemon route. The page and the outer channels can only fetch below
`/workflow/runs/{id}/files/`, which serves the run tree's folder: so every picture becomes a path relative to that folder,
and one written somewhere else (the shared component sheets under exports/, for example) is copied in first.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
from pathlib import Path
from typing import Any

_KEEP = ("data:", "blob:", "http://", "https://")


# Paths already made portable: the run page asks for every part's pictures every few seconds, and resolving a path on
# Windows costs milliseconds each. Only found files are remembered; a file that vanishes later just fails to load.
_found: dict[tuple[str, str], str] = {}
_found_lock = threading.Lock()


def portable_ref(ref: Any, folder: Path) -> Any:
    """`ref` as a path below `folder` when it names a file on disk; anything else unchanged."""
    if not isinstance(ref, str) or not ref or ref.startswith(_KEEP):
        return ref
    if not os.path.isabs(ref):
        return ref  # a daemon route ("/production/...") on Windows, or already relative to the folder
    key = (ref, str(folder))
    with _found_lock:
        known = _found.get(key)
    if known is not None:
        return known
    made = _portable(ref, folder)
    if made and not made.startswith("/"):
        with _found_lock:
            _found[key] = made
    return made


def _portable(ref: str, folder: Path) -> str:
    target = Path(ref)
    if not target.is_file():
        # On POSIX a daemon route ("/production/...") is absolute too; its first segment is no directory on disk,
        # while a vanished file's is (/tmp, /home, ...). A vanished file shows as no picture.
        route = ref.startswith("/") and not Path("/", target.parts[1]).is_dir() if len(target.parts) > 1 else False
        return ref if route else ""
    base = folder.resolve()
    resolved = target.resolve()
    try:
        return resolved.relative_to(base).as_posix()
    except ValueError:
        pass
    name = f"{hashlib.sha1(str(resolved).encode('utf-8')).hexdigest()[:12]}_{resolved.name}"
    copy = base / "refs" / name
    if not copy.is_file():
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolved, copy)
    return copy.relative_to(base).as_posix()


def portable_request(request: dict[str, Any], folder: Path) -> dict[str, Any]:
    """A copy of an interrupt request whose item pictures and reference picture the file route can serve."""
    out = dict(request)
    items = []
    for item in request.get("items") or []:
        if isinstance(item, dict):
            item = dict(item)
            source = item.get("imageUrl") or item.get("imagePath")
            if source:
                item["imageUrl"] = portable_ref(source, folder)
            if item.get("referencePath"):
                item["referenceUrl"] = portable_ref(item["referencePath"], folder)
        items.append(item)
    out["items"] = items
    data = request.get("data")
    if isinstance(data, dict) and data.get("referenceUrl"):
        out["data"] = {**data, "referenceUrl": portable_ref(data["referenceUrl"], folder)}
        if data.get("alternateUrl"):
            out["data"]["alternateUrl"] = portable_ref(data["alternateUrl"], folder)
    return out


_RESULT_KEYS = ("previewPath", "renderPath", "imagePath")
_INPUT_KEYS = ("referencesPath", "conceptPath", "imagePath", "referencePath")  # first the sheet that shows all of them


def input_picture(input: dict[str, Any] | None, folder: Path) -> str | None:
    """The picture a run was started from (a concept image, a reference), if any."""
    for key in _INPUT_KEYS:
        ref = portable_ref((input or {}).get(key), folder)
        if ref:
            return ref
    for row in (input or {}).get("pictures") or []:  # the VFX workshop's references
        ref = portable_ref(row["path"], folder)
        if ref:
            return ref
    return None


def part_pictures(input: dict[str, Any] | None, output: dict[str, Any] | None, folder: Path) -> dict[str, Any]:
    """What a child run's card shows: `preview` once it made a picture (a part's four-view sheet), and until then a
    `hint` — the part's crop of the concept, either as its own file or as the concept plus a crop box."""
    result = (output or {}).get("output") or {}
    preview = None
    renders = result.get("renders") if isinstance(result.get("renders"), dict) else {}
    for ref in [(result.get("sheet") or {}).get("path"), renders.get("lit"), renders.get("iso_color"),
                *(result.get(key) for key in _RESULT_KEYS)]:
        preview = portable_ref(ref, folder) or None
        if preview:
            break
    comp = (input or {}).get("component") or {}
    if not comp and isinstance((input or {}).get("members"), dict):
        boxes = [(row.get("component") or {}).get("cropBox") for row in input["members"].values()
                 if isinstance(row, dict)]
        boxes = [b for b in boxes if isinstance(b, list) and len(b) == 4]
        if boxes:
            comp = {"cropBox": [f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max))]}
    hint = None
    crop = portable_ref(comp.get("cropPath"), folder)
    if crop:
        hint = {"src": crop, "box": None}
    else:
        concept = input_picture(input, folder)
        box = comp.get("cropBox")
        if concept and isinstance(box, list) and len(box) == 4:
            hint = {"src": concept, "box": box}
    return {"preview": preview, "hint": hint}


# What a file can be. A step says it with `{"type": "sound", "path": "..."}`; of a plain path the ending says it.
ENDINGS = {
    "picture": (".png", ".jpg", ".jpeg", ".webp", ".gif"),
    "model": (".glb", ".gltf", ".fbx", ".obj", ".blend", ".usdz"),
    "sound": (".wav", ".mp3", ".ogg", ".flac"),
    "video": (".mp4", ".webm", ".mov"),
    "table": (".csv", ".tsv"),
    "file": (),  # none of these, or one whose kind says nothing; only found when a step says it
}
_KIND_OF = {ending: kind for kind, endings in ENDINGS.items() for ending in endings}


def found_files(value: Any, folder: Path) -> list[dict[str, Any]]:
    """The files a step's output points at, each once, with what it is and the key it sits under. `src` is a path the run's
    file route serves. Pictures from elsewhere are copied for that; any other file outside the run folder is only named."""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(kind: str, item: str, key: str) -> None:
        path = Path(item) if os.path.isabs(item) else folder / item
        if not path.is_file():
            return
        ident = str(path.resolve())
        if ident in seen:
            return
        seen.add(ident)
        if kind == "picture":
            src = portable_ref(str(path), folder) or None
        else:
            try:
                src = path.resolve().relative_to(folder.resolve()).as_posix()
            except ValueError:
                src = None
        found.append({"src": src, "name": path.name, "kind": kind, "key": key})

    def walk(item: Any, key: str, depth: int) -> None:
        if depth > 6:
            return
        if isinstance(item, dict):
            if isinstance(kind := item.get("type"), str) and kind in ENDINGS and isinstance(item.get("path"), str):
                add(kind, item["path"], key)
            for k, v in item.items():
                walk(v, f"{key}.{k}" if key else str(k), depth + 1)
        elif isinstance(item, (list, tuple)):
            for v in item:
                walk(v, key, depth + 1)
        elif isinstance(item, str) and 3 < len(item) < 1000 and "\n" not in item:
            if kind := _KIND_OF.get(os.path.splitext(item)[1].lower()):
                add(kind, item, key)

    walk(value, "", 0)
    return found


def delivery(folder: str, archive: str, base: Path) -> dict[str, Any]:
    """What a step has handed over, for the page: the files of the folder, each with what its ending says it is, and the archive.
    `src` is a path below `base` that the run's file route serves."""
    place = Path(folder)
    rows = sorted(path for path in place.iterdir() if path.is_file()) if place.is_dir() else []
    return {"name": place.name, "archive": portable_ref(archive, base) if os.path.isfile(archive) else None,
            "files": [{"src": portable_ref(str(path), base), "name": path.name, "kind": _KIND_OF.get(path.suffix.lower(), "file")} for path in rows]}


def brief(value: Any, depth: int = 0) -> Any:
    """A step's output cut down for reading: long text shortened, long lists cut, deep nesting folded."""
    if depth > 3:
        return "…"
    if isinstance(value, dict):
        return {str(k): brief(v, depth + 1) for k, v in list(value.items())[:60]}
    if isinstance(value, (list, tuple)):
        items = [brief(v, depth + 1) for v in value[:20]]
        return items + [f"… +{len(value) - 20}"] if len(value) > 20 else items
    if isinstance(value, str):
        return value if len(value) <= 300 else value[:300] + "…"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:300]
