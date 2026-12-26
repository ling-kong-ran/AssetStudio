"""HTTP of sets and of the picture: building a set, fetching its files, the pictures it is made of, and interfaces over a picture; and of
whole scenes on their way into game engines."""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import Field

from .. import engine_projects, uploads
from ..i18n import tr
from ..request_body import RequestBody, while_connected
from ..store import Problem, Store
from ..vfx_textures import decode_image_base64
from . import engines, look, pictures, sets

FOR_EVER = {"Cache-Control": "private, max-age=31536000, immutable"}


class SetBody(RequestBody):
    set: dict[str, Any]


class CoverBody(RequestBody):
    ui: list[dict[str, Any]]  # rows of a scene
    frame: int
    picture: str  # PNG as a data URL, in the size of the answer


class ExportBody(RequestBody):
    scene: dict[str, Any] | None = None
    sceneId: str | None = Field(default=None, min_length=1, description="The saved scene. With `scene`, which saved scene that is the state of.")
    name: str | None = Field(default=None, description="Left out, the name of the scene.")
    target: str
    format: str = Field(description="project: opens and plays by itself. package: a folder to unpack into a project.")
    leaveOut: list[str] | None = Field(default=None, description="What the person agreed to go without, see SCENE_INCOMPLETE.")


class SendBody(RequestBody):
    scene: dict[str, Any] | None = None
    sceneId: str = Field(min_length=1)
    name: str | None = None
    projectPath: str = Field(min_length=1)
    replaces: str | None = Field(default=None, min_length=1, description="`ident` of the scene in the project whose place it takes.")
    leaveOut: list[str] | None = None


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
        async with uploads.staged(request, store) as path:
            return await run_in_threadpool(lambda: pictures.keep(store, path.read_bytes()))

    @router.get("/pictures/{name}")
    def picture(name: str):
        place = pictures.find(store, name)
        return FileResponse(place, media_type=pictures.MIMES[place.suffix], headers=FOR_EVER)

    @router.post("/interfaces")
    def interfaces(body: CoverBody):
        """The picture with the interfaces of that frame over it."""
        return Response(look.covered(store, body.ui, body.frame, decode_image_base64(body.picture)), media_type="image/png")

    @router.post("/export")
    async def export(body: ExportBody, request: Request):
        """The scene for an engine, as a folder in the library: where it is, what to open and what differs there."""
        def work():
            engines.engine(body.target)
            scene, ident, title = engines.given(store, scene=body.scene, scene_id=body.sceneId, name=body.name)
            return engines.export(store, scene, body.target, body.format, title=title, ident=ident, allowed=body.leaveOut)

        return await while_connected(request, work)

    @router.post("/send/{target}")
    async def send(target: str, body: SendBody, request: Request):
        """Puts the scene into a game project, or its new version where the last one is: the receipt of `engine_place.place`."""
        def work():
            engines.engine(target)
            scene, ident, title = engines.given(store, scene=body.scene, scene_id=body.sceneId, name=body.name)
            # The folder comes from the system dialog in the app: remember it, an MCP agent may use only these.
            engine_projects.approve(store, body.projectPath)
            return engines.send(store, scene, target, body.projectPath, title=title, ident=ident, replaces=body.replaces, allowed=body.leaveOut)

        return await while_connected(request, work)

    return router
