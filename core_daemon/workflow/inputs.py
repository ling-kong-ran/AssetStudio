"""What the input boxes with a designing model have in common in their `prepare`: a request with words and uploads, or
the input an earlier run was started with, which is prepared again when that run is started again.

Of the uploads `prepare` keeps what it took from them, first of all `pictures`. So a completed input has `pictures`
where a request has `attachments`; what it says about them is checked, everything else is worked out anew."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

from .. import designing
from ..i18n import tr
from ..store import Problem


def is_completed(raw: dict[str, Any], request: frozenset[str], worked_out: frozenset[str]) -> bool:
    """Whether `raw` is the input of an earlier run. Refuses what neither it nor a request has; `worked_out` are the
    fields that `prepare` adds."""
    completed = "pictures" in raw
    unknown = sorted(set(raw) - ((request - {"attachments"}) | worked_out if completed else request))
    if unknown:
        raise Problem(422, tr("{where} 有不认识的字段：{fields}。可用字段：{allowed}。", where="input", fields=", ".join(unknown),
                              allowed=", ".join(sorted(request))), code="WORKFLOW_BAD_INPUT")
    return completed


def program_of(raw: dict[str, Any]) -> dict[str, Any]:
    """The agent program an input names and, with Codex, its model (`ai.named_in_run`), as a run that goes over to another program is
    handed them."""
    model = raw.get("cliModel")
    if model is not None and (raw.get("cli") != "codex" or not isinstance(model, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}", model)):
        raise Problem(422, tr("任务参数无效"), code="WORKFLOW_BAD_INPUT")
    return {"cli": raw.get("cli"), **({"cliModel": model} if model else {})}


def kept_file(store: Any, path: Any) -> Path:
    """A file that the input of an earlier run names, as long as it is still in the archive of the inputs."""
    folder = (Path(store.root) / "workflow_inputs").resolve()
    try:
        found = store.resolve(path).resolve()
        if found.is_file() and found.is_relative_to(folder):
            return found
    except (TypeError, ValueError, OSError):
        pass
    raise Problem(422, tr("有附件已经不在了，请重新添加"), code="WORKFLOW_BAD_INPUT")


def kept_pictures(store: Any, rows: Any) -> list[dict[str, Any]]:
    """The pictures of an earlier run, as long as they are still there."""
    kept = []
    try:
        for row in rows:
            path, seconds = kept_file(store, row["path"]), row["seconds"]
            film = {"film": str(kept_file(store, row["film"]))} if "film" in row else {}
            moment = {"seconds": None} if seconds is None else {"seconds": float(seconds), "video": int(row["video"])}
            kept.append({"path": str(path), **moment, **film})
    except (KeyError, TypeError, ValueError) as exc:
        raise Problem(422, tr("有附件已经不在了，请重新添加"), code="WORKFLOW_BAD_INPUT") from exc
    return kept


def drop_films(store: Any, run: dict[str, Any]) -> None:
    """The videos that only this run was started with, for `WorkflowDefinition.on_delete`."""
    from .records import Records

    def named(one: dict[str, Any]) -> set[str]:
        return {row["film"] for row in (one.get("input") or {}).get("pictures") or [] if row.get("film")}

    if films := named(run):
        for other in Records(store).runs(limit=1_000_000, parents_only=False):
            if other["run_id"] != run["run_id"]:
                films -= named(other)
        for film in films:
            Path(film).unlink(missing_ok=True)


def overview(store: Any, pictures: list[dict[str, Any]]) -> str | None:
    """All references with their seconds on one sheet: what the run page shows, so a person sees which moments of a video
    were taken."""
    if len(pictures) < 2:
        return None
    rows = [designing.Picture(str(i) if row["seconds"] is None else f"{row['seconds']:g} s", Path(row["path"]).read_bytes())
            for i, row in enumerate(pictures, 1)]
    return str(_archived(store, designing.sheet(rows)))


def _archived(store: Any, sheet: bytes) -> Path:
    from ..references import clean_image

    with tempfile.TemporaryDirectory(dir=store.stage) as folder:
        path = Path(folder) / "references.png"
        path.write_bytes(sheet)
        return clean_image(store, path)


def _as_files(store: Any, pictures: list[dict[str, Any]]) -> list[tuple[Path, str]]:
    """The references as files, each with what it is: a still by itself and as large as it is, the moments of a video together."""
    given = designing.references(pictures)
    single = {one.label: (Path(row["path"]), f"how the work looks {row['at']:g} s after its beginning, drawn before it was made" if "at" in row
                          else "a picture the person gave" if row["seconds"] is None
                          else f"the moment at {row['seconds']:g} s of a video the person gave") for one, row in zip(given, pictures)}
    shown = designing.shown(given)
    return [(_archived(store, shown.files[name]), f"{len(label)} moments of a video the person gave, one after another, each with its second above it, "
             "which was added and is not part of the picture")
            if isinstance(label, list) else single[label] for name, label in shown.labels.items()]


def add_to_question(store: Any, pictures: list[dict[str, Any]] | None, files: dict[str, Path]) -> str:
    """Lays the references beside the other `files` of a question. Returns what the question has to say about them."""
    said = []
    for number, (path, what) in enumerate(_as_files(store, pictures or []), 1):
        name = f"reference_{number}{path.suffix}"
        files[name] = path
        said.append(f"{name} is {what}.")
    drawn = any("at" in row for row in pictures or [])
    return ("\n" + ("What was asked for was drawn first. " if drawn else "The person gave more pictures with the request. ") + " ".join(said)
            + " They count like the words of the request. Boxes and positions in an image never refer to them.") if said else ""


def add_to_drawing(store: Any, pictures: list[dict[str, Any]] | None, references: list[Path]) -> str:
    """Puts the references behind the other `references` of a drawing, where a file has no name but a place."""
    said = []
    for path, what in _as_files(store, pictures or []):
        references.append(path)
        said.append(f"Reference {len(references)} is {what}.")
    return " " + " ".join(said) if said else ""
