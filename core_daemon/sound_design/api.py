"""HTTP of the sound workshop: the format, rendering, the library, export, and the sounds of a scene."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import Field
from starlette.background import BackgroundTask

from .. import engine_projects, scenes, uploads
from ..request_body import RequestBody
from ..store import Store
from . import clips, deal, engines, library, make, schema

Category = Literal["sfx", "ambient", "voice"]
Name = Annotated[str, Field(min_length=1, pattern=r"\S")]
Format = Literal["wav", "ogg"]
Target = Literal["godot", "unity", "unreal"]
MEDIA = {"wav": "audio/wav", "ogg": "audio/ogg"}
FRESH = {"Cache-Control": "no-store"}


class RenderBody(RequestBody):
    design: dict[str, Any]
    clips: dict[str, dict[str, str]] = Field(default_factory=dict)
    seed: int = Field(default=0, ge=0, lt=make.SEED)
    take: int = Field(default=0, ge=0, lt=make.TAKES)


class SaveBody(RequestBody):
    design: dict[str, Any]
    clips: dict[str, dict[str, str]] = Field(default_factory=dict)
    name: Name
    category: Category
    prompt: str = ""
    seed: int = Field(default=0, ge=0, lt=make.SEED)
    takes: list[Annotated[int, Field(ge=0, lt=make.TAKES)]] = Field(default=[0], min_length=1, max_length=make.TAKES)


class RenameBody(RequestBody):
    name: Name


class ExportBody(RequestBody):
    ids: list[str] = Field(min_length=1)
    target: Literal["files"] | Target
    format: Format | None = Field(default=None, description="Of `files`, wav when left out. An engine gets what it imports best.")


class SendBody(RequestBody):
    ids: list[str] = Field(min_length=1, max_length=make.TAKES, description="The takes of one sound that come along.")
    projectPath: str = Field(min_length=1)
    replaces: str | None = Field(default=None, min_length=1, description="`ident` of the sound in the project whose place it takes.")


class DealBody(RequestBody):
    scene: dict[str, Any]
    row: str | None = Field(default=None, min_length=1, max_length=80, description="The actor or effect whose sounds are dealt; left out, all of them.")


def create_router(store: Store) -> APIRouter:
    router = APIRouter(tags=["sound"])

    @router.get("/production/sfx/format")
    def sound_format() -> dict[str, Any]:
        """The definitions behind a sound design, from which the workshop builds its forms, and the sounds that ship with the app."""
        return {**schema.tables(), "maxTakes": make.TAKES, "presets": clips.presets()}

    @router.post("/production/sfx/render")
    def sound_render(body: RenderBody) -> dict[str, Any]:
        """One take of a design to listen to and to look at. Nothing is stored."""
        return make.preview(store, body.design, clips.sources_of(body.clips), seed=body.seed, number=body.take)

    @router.post("/production/sfx/save")
    def sound_save(body: SaveBody) -> dict[str, Any]:
        """Takes of a design as entries of the library that belong together, and the sources their recordings have from now on."""
        audio = make.save(store, body.design, clips.sources_of(body.clips), name=body.name.strip(), category=body.category, prompt=body.prompt,
                          seed=body.seed, takes=body.takes)
        return {"audio": audio, "clips": make.of_asset(store, audio[0]["id"])["clips"]}

    @router.get("/production/sfx/library")
    def sound_library(project: str | None = None) -> dict[str, Any]:
        items, unreadable = library.read(store, project=project)
        return {"items": items, "unreadable": unreadable}

    @router.post("/production/sfx/import")
    async def sound_import(request: Request, name: Name, category: Category) -> dict[str, Any]:
        """A recording or a finished sound in any format a decoder on this computer reads. The body is the file itself."""
        async with uploads.staged(request, store) as path:
            return {"audio": await run_in_threadpool(library.add_file, store, data=path, name=name, category=category)}

    @router.post("/production/sfx/export")
    def sound_export(body: ExportBody) -> Response:
        archive = Path(store.stage) / f"sounds_{secrets.token_hex(8)}.zip"
        try:
            with archive.open("wb") as out:
                engines.packed(store, body.ids, body.target, out, body.format)
        except BaseException:
            archive.unlink(missing_ok=True)
            raise
        return FileResponse(archive, media_type="application/zip", headers=FRESH, background=BackgroundTask(archive.unlink, missing_ok=True))

    @router.post("/production/sfx/send/{target}")
    def sound_send(target: Target, body: SendBody) -> dict[str, Any]:
        """Puts one sound into a game project, or its new version where the last one is: the receipt of `engine_place.place`."""
        # The folder comes from the system dialog in the app: remember it, an MCP agent may use only these.
        engine_projects.approve(store, body.projectPath)
        return engines.send(store, body.ids, target, body.projectPath, replaces=body.replaces)

    @router.get("/production/sfx/file/{ident}")
    def sound_file(ident: str, format: Format = "wav") -> Response:
        if format == "wav":
            return FileResponse(library.path(store, ident), media_type=MEDIA[format], headers=FRESH)
        return Response(content=library.as_ogg(store, ident), media_type=MEDIA[format], headers=FRESH)

    @router.get("/production/sfx/{ident}/design")
    def sound_design(ident: str) -> dict[str, Any]:
        """The design an entry goes on from: its own, or for a recording one that plays it."""
        return make.to_change(store, ident)

    @router.get("/production/sfx/{ident}/usage")
    def sound_usage(ident: str) -> dict[str, Any]:
        """The saved scenes that play an entry, and how many scenes could not be read."""
        return scenes.with_sound(store, ident)

    @router.post("/production/sfx/{ident}/rename")
    def sound_rename(ident: str, body: RenameBody) -> dict[str, Any]:
        return {"audio": library.rename(store, ident, body.name)}

    @router.delete("/production/sfx/{ident}")
    def sound_delete(ident: str) -> dict[str, Any]:
        return library.delete(store, ident)

    @router.post("/production/scene/sounds/deal")
    def scene_sounds(body: DealBody) -> dict[str, Any]:
        """The sound clips of a scene with those that the `sounds` of its rows ask for dealt anew."""
        return deal.dealt(store, body.scene, None if body.row is None else [body.row])

    return router
