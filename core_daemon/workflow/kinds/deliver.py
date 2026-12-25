"""Hands the result over: files, tables and assets under the names given here, as a folder and as an archive.

It goes through the one export gate (`presets/paid_export.authorize_export`), like every other export."""

import re

from ...i18n import tr
from ..package import types as t, values as v
from .base import Group, Setting, StepKind, Worked, Written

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


DELIVER = StepKind(
    name="deliver", version=1, by="program", delivers=True, label=lambda: tr("交付"), text=lambda: tr("把结果整理成一个文件夹和一个压缩包"),
    settings={
        "name": Setting(Worked(t.TEXT)),
        # What it is exported for, as every export says it.
        "target": Setting(Worked(t.TEXT)),
        "files": Setting(Group({
            "each": Setting(Worked(t.listing(t.ANY)), default=None),
            "name": Setting(Worked(t.TEXT, per_entry=True)),
            "file": Setting(Worked(t.handed(*t.FILES, *t.ASSETS), per_entry=True), default=None),
            "data": Setting(Worked(t.DATA, per_entry=True), default=None),
        }, many="list", words=_words, rules=_file_rules)),
    },
    result=lambda written: t.record(folder=t.TEXT, archive=t.file("file")), rules=_rules,
)
