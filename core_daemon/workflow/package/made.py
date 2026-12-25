"""Files on their way through a run: what a step made is taken over, an asset of the library is handed on as a file, and whether an input
is still the same is judged by what its files hold.

A program and an agent name a file they made by its path, relative to the folder they worked in. In the results of a run it stands as
`{"type": "picture", "path": "..."}` and lies in the run's folder."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from PIL import Image

from ... import agent_files, references
from ...i18n import tr
from ...store import Problem
from .. import inputs
from ..files import ENDINGS
from . import types as t
from .types import Type
from .values import Packed

UNLIKE = "WORKFLOW_RESULT"
IN_LIBRARY = ("model-asset", "motion")  # assets that are a file in the library, a GLB


def unlike(step: str, reason: str) -> Problem:
    """What a step gave is not what the package declares."""
    return Problem(422, tr("步骤 {step} 的结果和声明的不一致：{reason}", step=step, reason=reason), code=UNLIKE, extra={"reason": reason})


def as_paths(kind: Type) -> Type:
    """The type as whoever makes the files gives it: a file is the text of its path."""
    return kind.but(format=None if kind.format in t.FILES else kind.format, items=as_paths(kind.items) if kind.items else None,
                    properties={name: as_paths(one) for name, one in kind.properties.items()})


def taken_over(value: Any, kind: Type, step: Any, folder: Path, given: Iterable[str] = (),
               elsewhere: Callable[[str, str], Path | None] = lambda raw, form: None) -> Any:
    """`value` as the result of the step, with every file it names moved from `folder` into the folder of the run. `given`: files the step
    was handed, which it may name as well; one that goes with the step is copied. `elsewhere` (what stands there, the form of the file)
    finds a file that lies in another place, which is copied. Nothing is moved before everything has been found good."""
    if reason := t.mismatch(value, as_paths(kind), quote=False):
        raise unlike(step.id, reason)
    root, known = folder.resolve(), set(given)
    found: dict[tuple[str, str], tuple[Path, str]] = {}  # (what stands there, form) -> the file, and what becomes of it

    def look(raw: str, form: str, place: str) -> str:
        other = Path(raw) if raw in known else elsewhere(raw, form)
        path = (other or root / raw).resolve()
        if other is None and not path.is_relative_to(root):
            raise unlike(step.id, f"{place}: names a file outside of the folder it works in")
        if not path.is_file() or not path.stat().st_size:
            raise unlike(step.id, f"{place}: names a file that is not there or is empty")
        if ENDINGS[form] and path.suffix.lower() not in ENDINGS[form]:
            raise unlike(step.id, f"{place}: must be {t.called(t.file(form))}, a file that ends in {t.listed(ENDINGS[form])}")
        if form == "picture" and not _is_picture(path):
            raise unlike(step.id, f"{place}: names a file that is no picture")
        # A file that was handed over and does not go with the step stays where it is.
        found[raw, form] = path, "move" if other is None else "stay" if raw in known and not path.is_relative_to(step.folder.resolve()) else "copy"
        return raw

    def asset(raw: str, form: str, place: str) -> str:
        try:
            need_asset(step.ctx.store, form, raw)
        except Problem as exc:
            if exc.status != 404:
                raise
            raise unlike(step.id, f"{place}: names {t.called(t.file(form))} that is not there") from None
        return raw

    def walk(one: Any, kind: Type, place: str, use: Callable[[str, str, str], Any], forms: Sequence[str]) -> Any:
        if one is None:
            return None
        if kind.format in forms:
            return use(one, kind.format, place)
        if kind.kind == "object":
            return {name: walk(inner, kind.properties[name], f"{place}.{name}".lstrip("."), use, forms) for name, inner in one.items()}
        if kind.kind == "array" and kind.items:
            return [walk(inner, kind.items, f"{place}[{n}]", use, forms) for n, inner in enumerate(one)]
        return one

    walk(value, kind, "", look, t.FILES)
    walk(value, kind, "", asset, t.ASSETS)
    target: Path | None = None
    now: dict[Path, str] = {}
    for path, becomes in found.values():
        if path in now:
            continue
        if becomes == "stay":
            now[path] = str(path)
            continue
        target = target or step.ctx.new_dir()
        there = target / (path.relative_to(root) if becomes == "move" else Path("given", str(len(now)), path.name))
        there.parent.mkdir(parents=True, exist_ok=True)
        (shutil.move if becomes == "move" else shutil.copyfile)(path, there)
        now[path] = str(there)
    return walk(value, kind, "", lambda raw, form, place: {"type": form, "path": now[found[raw, form][0]]}, t.FILES)


def _is_picture(path: Path) -> bool:
    try:
        with Image.open(path) as picture:
            picture.verify()
        return True
    except (OSError, SyntaxError, ValueError):  # what Pillow raises for a file that is none, or half of one
        return False


# ---------------------------------------------------------------- what the person hands in

def taken_in(store: Any, value: Any, kind: Type, *, kept: bool = False) -> Any:
    """A file that was filled in is kept with the inputs of the workflows, because the one in the upload folder goes; an
    asset has to be in the library. `kept`: the value of an earlier run, whose files are there already."""
    if value is None:
        return None
    if kind.kind == "array" and kind.items:
        return [taken_in(store, one, kind.items, kept=kept) for one in value]
    if kind.format == "model-asset":
        store.asset(value)
    if kind.format not in t.FILES:
        return value
    if kept:
        return {**value, "path": str(inputs.kept_file(store, value["path"]))}
    (_, _, path), = agent_files.attachment_files(store, [value])
    if value["type"] == "picture":
        return {**value, "path": str(references.clean_image(store, path))}
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    target = Path(store.root) / "workflow_inputs" / "files" / f"{digest}{path.suffix.lower()}"
    target.parent.mkdir(parents=True, exist_ok=True)
    references.archive_once(target, path.read_bytes())
    return {**value, "path": str(target)}


# ---------------------------------------------------------------- assets of the library

def need_asset(store: Any, form: str, ident: str) -> None:
    """Refuse an asset that is not there, or that this person may not use now."""
    if form in IN_LIBRARY:
        store.check_asset_access(ident)
    elif form == "scene":
        from ... import scenes

        scenes.summary(store, ident)
    else:
        raise ValueError(f"{form} is no entry of the library")  # `no_effect` keeps the reader from accepting one


def no_effect(written: Any, name: str) -> None:
    """For the rules of a kind: an effect lives in the window of the app and has no entry in the library that could be looked up."""
    if any(one.format == "effect" for one in written.type(name).inside()):
        written.fault(name, "an effect cannot be a result here: it has no entry of its own in the library")


def library_file(ctx: Any, ident: str) -> bytes:
    """The content of an asset, after the check whether this person may use it."""
    data = ctx.store.read_asset_bytes(ident, purpose="internal")
    came_from(ctx, ident)
    return data


def came_from(ctx: Any, *idents: str) -> None:
    """Remember for the whole run which paid content its files may hold. A file does not say what it was made from, so whatever this run
    hands over from now on counts as made from every asset that went into it."""
    for preset in ctx.store.combined_origin_presets(*idents):
        noted = _noted(ctx)
        noted.mkdir(parents=True, exist_ok=True)
        (noted / preset).touch()


def paid_origins(ctx: Any) -> list[str]:
    noted = _noted(ctx)
    return sorted(one.name for one in noted.iterdir()) if noted.is_dir() else []


def _noted(ctx: Any) -> Path:
    return ctx.run_dir / ".paid_origins"  # with the dot no step can be called like it


# ---------------------------------------------------------------- whether it is the same

def is_file(value: Any) -> bool:
    return isinstance(value, Mapping) and set(value) == {"type", "path"} and value["type"] in t.FILES


def content(value: Any) -> str:
    """The SHA-256 of a value, in which a file counts with what it holds and not with where it lies."""
    def plain(one: Any) -> Any:
        if is_file(one) and Path(one["path"]).is_file():
            with open(one["path"], "rb") as stream:
                return {"type": one["type"], "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
        if isinstance(one, Mapping):
            return {name: plain(inner) for name, inner in one.items()}
        return [plain(inner) for inner in one] if isinstance(one, list) else one

    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# ---------------------------------------------------------------- what is handed to a step

def flat(files: Mapping[str, Any]) -> Iterable[Any]:
    """Every file under the names of a `files` setting, without the ones that are missing."""
    for one in files.values():
        yield from (inner for inner in one if inner is not None) if isinstance(one, list) else () if one is None else (one,)


def by_name(files: Mapping[str, Any], use: Callable[[Any], Any]) -> dict[str, Any]:
    """`files` as they stand in a setting, with `use` of each instead of the file: one, or a list. What is missing stays None."""
    return {name: [None if inner is None else use(inner) for inner in one] if isinstance(one, list) else None if one is None else use(one)
            for name, one in files.items()}


@dataclass(frozen=True)
class Handed:
    """One file for a step. `form`: one of `t.FILES`, an asset of the library, or `packed` for a file or folder of the package."""

    form: str
    value: Any


def numbered(files: Mapping[str, Any], kind: Type) -> dict[str, Handed]:
    """What stands in a `files` setting, with a name for every single file: of a list `<name>-1`, `<name>-2`, of entries with an id
    `<name>-<id>`. What is missing is left out. `kind`: the type of the setting."""
    found: dict[str, Handed] = {}

    def add(name: str, value: Any, kind: Type) -> None:
        if value is not None:
            found[name] = Handed(value["type"] if is_file(value) else "packed" if isinstance(value, Packed) else str(kind.format), value)

    for name, one in files.items():
        inside = kind.properties[name]
        if not isinstance(one, list):
            add(name, one, inside)
            continue
        entry = inside.items or t.ANY
        file = next((field for field, inner in entry.properties.items() if inner.format in (*t.FILES, *t.ASSETS, *t.PACKAGED)), None)
        for number, value in enumerate(one, 1):
            if file is None:
                add(f"{name}-{number}", value, entry)
            else:
                add(f"{name}-{value['id']}", value[file], entry.properties[file])
    return found
