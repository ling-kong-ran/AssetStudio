"""/production/presets: the finished assets of every kind. What a workshop does with one (put it on a character, place it
in a scene, start it) stays with that workshop."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response

from . import library, store
from ..i18n import tr
from ..request_body import RequestBody
from ..store import Problem

router = APIRouter()


class UnlockBody(RequestBody):
    # The price the person agreed to: the unlock is refused when it has changed since.
    expectedCredits: int | None = None


@router.get("/production/presets")
def presets(family: str, refresh: bool = False, bundledOnly: bool = False) -> dict[str, Any]:
    """The assets of one kind and the state of the store. `refresh` reloads local metadata and asks the cloud again. `bundledOnly` lists what ships
    with the app, at once: the full list may wait for the cloud."""
    if refresh:
        store.invalidate_catalog()
    return {**library.listing(family, refresh=refresh, bundled_only=bundledOnly), "store": store.status()}


@router.get("/production/presets/status")
def status() -> dict[str, Any]:
    return {**store.status(), "progress": store.progress()}


@router.post("/production/presets/{asset_id}/download")
def download(asset_id: str) -> dict[str, Any]:
    return {"ok": True, "progress": store.start_download(asset_id)}


@router.get("/production/presets/{asset_id}/thumbnail")
def thumbnail(asset_id: str) -> Response:
    data = store.thumbnail(asset_id)
    if not data:
        raise Problem(404, tr("没有缩略图"), code="NO_THUMBNAIL")
    media = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg" if data[:3] == b"\xff\xd8\xff" else "image/webp"
    return Response(content=data, media_type=media, headers={"Cache-Control": "max-age=3600"})


@router.post("/production/presets/{asset_id}/unlock")
def unlock(asset_id: str, body: UnlockBody | None = None) -> dict[str, Any]:
    return {"ok": True, **library.unlock(asset_id, expected=body.expectedCredits if body else None)}
