"""Hands the result over: files, tables and assets under the names given here, as a folder and as an archive in the folder of the run.

It goes through the one export gate (`presets/paid_export.authorize_export`), like every other export. Everything is made in the folder of
the step, and moved into that of the run when it is finished and `paid.export` has said yes, so half a delivery never lies there. A name
without an ending gets the one of its file; an asset is a GLB."""

import json
import re
import shutil
from pathlib import Path
from typing import Any, Iterator

from ...i18n import tr
from ...presets import paid_export
from ...store import Problem
from ...ui_design.engines.describe import file_name
from ..package import made, types as t, values as v
from .base import Group, Setting, Step, StepKind, Worked, Written

GIVEN = "a file or an asset"
FILE_NAME = re.compile(r"[^<>:\"/\\|?*\x00-\x1f]{1,120}")


def _words(written: Written) -> dict[str, t.Type]:
    if not written.has("each"):
        return {}
    each = written.type("each")
    return {"item": each.items if each.kind == "array" and each.items else t.ANY}


def _file_rules(written: Written) -> None:
    if written.has("file") == written.has("data"):
        written.fault("", "has either \"file\" (a file or an asset) or \"data\" (written as JSON)")


def _rules(written: Written) -> None:
    names: set[str] = set()
    for one in written.groups("files"):
        node = one.nodes.get("name")
        node = node.node if isinstance(node, v.PerEntry) else node
        if isinstance(node, v.Plain) and isinstance(node.plain, str):
            if not FILE_NAME.fullmatch(node.plain) or node.plain.strip(". ") != node.plain:
                one.fault("name", "must be the name of a file, without a folder")
            if one.has("each"):
                one.fault("name", "every entry needs a name of its own: take it from \"item\"")
            if node.plain.lower() in names:
                one.fault("name", f"{node.plain!r} is there already")
            names.add(node.plain.lower())


NOTICE = "assetstudio-licence.json"  # beside files that hold paid content


def _entries(step: Step) -> Iterator[tuple[str, dict[str, Any]]]:
    """Name -> `file` or `data` of everything that is handed over."""
    for one in step.settings["files"]:
        for words in [{}] if one["each"] is None else [{"item": item} for item in one["each"]]:
            what = "data" if one["file"] is None else "file"
            given = one[what].value(**words)
            ending = "" if what == "data" else ".glb" if isinstance(given, str) else Path(given["path"]).suffix
            name = one["name"].value(**words)
            yield name if Path(name).suffix else name + ending, {what: given}


def _run(step: Step) -> dict[str, Any]:
    from ..package import paid

    ctx, files, taken = step.ctx, list(_entries(step)), {NOTICE}
    for name, _ in files:
        if not FILE_NAME.fullmatch(name) or name.strip(". ") != name:
            raise Problem(422, tr("步骤 {step} 要交付的文件名不能用：{name}", step=step.id, name=name), code="WORKFLOW_RESULT")
        if name.lower() in taken:
            raise Problem(422, tr("步骤 {step} 要交付的两个文件同名：{name}", step=step.id, name=name), code="WORKFLOW_RESULT")
        taken.add(name.lower())
    assets = [one["file"] for _, one in files if isinstance(one.get("file"), str)]
    grant = paid_export.authorize_export(ctx.store, target=f"workflow_{step.settings['target']}", asset_ids=assets, preset_ids=made.paid_origins(ctx))
    folder = step.folder / "delivery" / file_name(step.settings["name"])
    folder.mkdir(parents=True)
    for name, one in files:
        ctx.check_cancelled()
        if "data" in one:
            (folder / name).write_text(json.dumps(one["data"], ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            continue
        asset = one["file"] if isinstance(one["file"], str) else ""
        data = made.library_file(ctx, asset) if asset else step.file(one["file"]).read_bytes()
        (folder / name).write_bytes(grant.stamp_glb_bytes(data, asset_id=asset) if data[:4] == b"glTF" else grant.apply_export_bytes(data))
    if grant.contains_paid:
        (folder / NOTICE).write_text(json.dumps({**grant.manifest_fields(), "licenceNotice": grant.report_line()}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    archive = Path(shutil.make_archive(str(folder), "zip", folder))
    paid.export(ctx)
    there = ctx.new_dir()
    for one in (folder, archive):
        shutil.move(one, there)
    return {"folder": str(there / folder.name), "archive": {"type": "file", "path": str(there / archive.name)}}


DELIVER = StepKind(
    name="deliver", version=1, by="program", delivers=True, exports=lambda written: True, label=lambda: tr("交付"), text=lambda: tr("把结果整理成一个文件夹和一个压缩包"),
    settings={
        "name": Setting(Worked(t.TEXT)),
        # What it is exported for, as every export says it.
        "target": Setting(Worked(t.TEXT)),
        "files": Setting(Group({
            "each": Setting(Worked(t.listing(t.ANY)), default=None),
            "name": Setting(Worked(t.TEXT, per_entry=True)),
            "file": Setting(Worked(t.handed(*t.FILES, *made.IN_LIBRARY), per_entry=True), default=None),
            "data": Setting(Worked(t.DATA, per_entry=True), default=None),
        }, many="list", words=_words, rules=_file_rules)),
    },
    result=lambda written: t.record(folder=t.TEXT, archive=t.file("file")), rules=_rules, run=_run,
)
