"""Settings > Limits: what the limits of the app are, and changing them (`const.py`)."""

from __future__ import annotations

import json
import threading
from typing import Any

from fastapi import APIRouter
from pydantic import StrictFloat, StrictInt

from . import const, damaged_files, shared_files
from .i18n import tr
from .request_body import RequestBody
from .store import Problem, Store

_saving = threading.Lock()


class LimitBody(RequestBody):
    value: StrictInt | StrictFloat | None  # None: ours again


def _changed() -> dict[str, int | float]:
    try:
        return dict(const.changed())
    except (OSError, ValueError) as exc:
        raise Problem(500, tr("改过的限制读不出来（{path}：{reason}），现在按默认值执行。改任意一项会重新建立这个文件，原文件留在旁边。",
                              path=const.file(), reason=exc), code="LIMITS_UNREADABLE") from exc


def listed() -> dict[str, Any]:
    try:
        mine, unreadable = _changed(), None
    except Problem as exc:
        mine, unreadable = {}, str(exc)
    groups = []
    for group, about in const.GROUPS.items():
        groups.append({"id": group, "name": about["name"], "limits": [
            {"id": f"{group}.{key}", "value": mine.get(f"{group}.{key}", entry["value"]), "standard": entry["value"], "fixed": bool(entry.get("fixed")),
             "whole": const.whole(f"{group}.{key}"),
             **{field: entry[field] for field in ("name", "unit", "why", "least", "most") if field in entry}}
            for key, entry in about["limits"].items()]})
    return {"groups": groups, "unreadable": unreadable}


def change(store: Store, name: str, value: int | float | None) -> dict[str, Any]:
    entry = const.ENTRIES.get(name)
    if entry is None:
        raise Problem(404, tr("没有这一项限制：{name}", name=name), code="NO_SUCH_LIMIT")
    if entry.get("fixed"):
        raise Problem(409, tr("这一项由文件格式或显卡决定，不能改"), code="LIMIT_FIXED")
    if value is not None and not const.fits(name, value):
        if "least" in entry or "most" in entry:
            raise Problem(422, tr("要填 {least} 到 {most} 之间的数", least=entry.get("least", 0), most=entry.get("most", "∞")), code="LIMIT_VALUE")
        raise Problem(422, tr("要填大于 0 的整数") if const.whole(name) else tr("要填大于 0 的数"), code="LIMIT_VALUE")
    with _saving:
        mine = damaged_files.for_saving(store, const.file(), _changed)
        mine.pop(name, None)
        if value is not None and value != entry["value"]:
            mine[name] = value
        shared_files.write_text(const.file(), json.dumps(mine, ensure_ascii=False, indent=2))
    return listed()


def create_router(store: Store) -> APIRouter:
    const.use(store.root)
    router = APIRouter(prefix="/production/limits", tags=["limits"])

    @router.get("")
    def limits() -> dict[str, Any]:
        return listed()

    @router.put("/{name}")
    def change_limit(name: str, body: LimitBody) -> dict[str, Any]:
        return change(store, name, body.value)

    return router
