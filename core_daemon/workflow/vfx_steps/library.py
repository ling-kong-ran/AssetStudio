"""Baked effects in the active project. Similar motions share a tile."""

from __future__ import annotations

import re
from contextlib import closing
from pathlib import Path

from . import distinct


def _preview(base: Path, choice, component="_") -> str | None:
    """Only return the relative folder. Legacy results used the last completed capture."""
    folder = base / "preview" / component
    if not folder.is_dir():
        return None
    if choice is None:
        entries = sorted((p for p in folder.iterdir() if p.name.isdecimal()), key=lambda p: int(p.name), reverse=True)
    elif isinstance(choice, str) and choice.isdecimal():
        entries = [folder / choice]
    else:
        return None
    for entry in entries:
        if (entry / "stage.png").is_file() and (entry / "sequence.webp").is_file():
            return entry.relative_to(base).as_posix()
    return None


def _profile(row, root):
    folder = row["preview"]
    if not folder:
        return None
    return distinct.captured(root / "workflow_runs" / row["runId"] / folder / "sequence.webp")


def _group(rows, root):
    # Keep the newest version visible without hiding the original runs.
    stock = []
    for row in sorted(rows, key=lambda r: (r["updatedAt"], r["runId"]), reverse=True):
        sample = _profile(row, root)
        for chosen, other in stock:
            if sample is None or other is None or chosen["projectId"] != row["projectId"]:
                continue
            result = distinct.match(sample, row["mechanism"], other, chosen["mechanism"])
            if result["similar"]:
                chosen["variants"].append({"name": row["name"], "runId": row["runId"], **result})
                break
        else:
            stock.append((row, sample))
    return sorted((item for item, _ in stock), key=lambda r: r["updatedAt"], reverse=True)


def baked_library(store, records, project):
    rows = records.baked_vfx(project)
    if not rows:
        return []
    with closing(store.connect()) as db:
        names = dict(db.execute("SELECT id, name FROM assets WHERE source='vfx'").fetchall())
    result = []
    seen = set()
    for row in rows:
        d, run = row["digest"], row["root_run_id"] or row["run_id"]
        component = row["component_id"] or "_"
        if not re.fullmatch(r"_|piece[0-9]{3}", component):
            continue
        uid = d.get("assetId")
        if (d.get("passed") is not True or uid not in names or uid in seen
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", run)):
            continue
        seen.add(uid)
        folder = _preview(Path(store.root) / "workflow_runs" / run, d.get("previewIndex"), component)
        result.append({
            "mechanism": d.get("mechanism") or "", "variants": [],
            "id": uid, "runId": run, "memberId": row["run_id"], "projectId": row["project_id"], "name": names[uid].removesuffix(".glb"),
            "brief": row["title"],
            "preview": folder, "category": d.get("category"), "updatedAt": row["updated_at"],
        })
    return _group(result, Path(store.root))
