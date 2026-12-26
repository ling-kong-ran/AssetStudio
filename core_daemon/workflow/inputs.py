"""What the input boxes with a designing model have in common in their `prepare`: a request with words and uploads, or
the input an earlier run was started with, which is prepared again when that run is started again.

Of the uploads `prepare` keeps what it took from them, first of all `pictures`. So a completed input has `pictures`
where a request has `attachments`; what it says about them is checked, everything else is worked out anew."""

from __future__ import annotations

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
    from ..references import clean_image

    if len(pictures) < 2:
        return None
    rows = [designing.Picture(str(i) if row["seconds"] is None else f"{row['seconds']:g} s", Path(row["path"]).read_bytes())
            for i, row in enumerate(pictures, 1)]
    with tempfile.TemporaryDirectory(dir=store.stage) as folder:
        path = Path(folder) / "references.png"
        path.write_bytes(designing.sheet(rows))
        return str(clean_image(store, path))
