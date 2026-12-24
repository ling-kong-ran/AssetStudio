"""HTTP of sets and of the picture: building a set, fetching its files, the pictures it is made of, and interfaces over a picture."""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response

from ..i18n import tr
from ..request_body import RequestBody
from ..store import Problem, Store
from ..vfx_textures import decode_image_base64
from . import look, pictures, sets

FOR_EVER = {"Cache-Control": "private, max-age=31536000, immutable"}


class SetBody(RequestBody):
    set: dict[str, Any]


class CoverBody(RequestBody):
    ui: list[dict[str, Any]]  # rows of a scene
    frame: int
    picture: str  # PNG as a data URL, in the size of the answer


def create_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/production/scene")

    @router.post("/set/build")
    def build(body: SetBody):
        """What `built.json` says, with the places of the model and of the sky."""
        built = sets.build(store, body.set)
        place = f"/production/scene/set/file/{built.digest}"
        return {**built.about, "digest": built.digest, "glb": f"{place}/set.glb", "sky": f"{place}/sky.hdr"}

    @router.get("/set/file/{digest}/{name}")
    def file(digest: str, name: str):
        built = sets.find(store, digest) if re.fullmatch(r"[0-9a-f]{32}", digest) else None
        if built is None or name not in sets.FILES:
            raise Problem(404, tr("没有这个布景文件"), code="SCENE_SET")
        return FileResponse(built.file(name), media_type=sets.FILES[name], headers=FOR_EVER)

    @router.post("/pictures")
    async def add_picture(request: Request):
        """The body is the picture itself."""
        pictures.fits(int(request.headers.get("content-length") or 0))  # before all of it is read; `keep` counts what came
        return await run_in_threadpool(pictures.keep, store, await request.body())

    @router.get("/pictures/{name}")
    def picture(name: str):
        place = pictures.find(store, name)
        return FileResponse(place, media_type=pictures.MIMES[place.suffix], headers=FOR_EVER)

    @router.post("/interfaces")
    def interfaces(body: CoverBody):
        """The picture with the interfaces of that frame over it."""
        return Response(look.covered(store, body.ui, body.frame, decode_image_base64(body.picture)), media_type="image/png")

    return router
