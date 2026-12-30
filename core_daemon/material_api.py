"""AssetStudio material editor. All file identities are local hashes, never client paths."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from pydantic import Field, StrictInt

from . import material_center as center, material_nodes, uploads
from .input_checks import InputError
from .request_body import RequestBody, while_connected
from .store import Problem


class Surface(RequestBody):
    assetId: str
    sha256: str
    node: StrictInt
    primitive: StrictInt


class Channel(RequestBody):
    surface: Surface
    slot: str


class InputMap(Channel):
    imageId: str


class Design(RequestBody):
    prompt: str
    graph: dict[str, Any] | None = None
    images: list[str] = Field(default_factory=list)
    sources: list[InputMap] = Field(default_factory=list)
    surface: Surface | None = None


class Bake(Design):
    graph: dict[str, Any]
    name: str
    side: StrictInt
    parent: str | None = None


class Repair(RequestBody):
    graph: dict[str, Any]
    images: list[str] = Field(default_factory=list)


class Apply(RequestBody):
    surface: Surface
    scope: Literal["instance", "shared"]
    patch: dict[str, Any]
    versionId: str | None = None
    slots: list[str] = Field(default_factory=list)
    snapshot: bool


class Save(RequestBody):
    name: str


class Study(RequestBody):
    concept: str
    prompt: str
    palette: dict[str, list] = Field(default_factory=dict)
    current: str | None = None


def _checked(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except InputError as exc:
        raise Problem(422, exc.user_message, code="MATERIAL_INPUT") from exc
    except ValueError as exc:
        raise Problem(422, str(exc), code="MATERIAL_INPUT") from exc


def create_router(store):
    router = APIRouter(prefix="/production/materials")

    @router.get("")
    def index():
        return center.library(store)

    @router.get("/samples")
    def samples():
        return center.samples(store)

    @router.post("/study")
    async def study(body: Study, request: Request):
        from .workflow.model3d import material_line
        return await while_connected(request, _checked, material_line.study, store, **body.model_dump())

    @router.get("/models/{asset_id}")
    def inventory(asset_id: str):
        return _checked(center.inventory, store, asset_id)

    @router.post("/geometry")
    async def measures(body: Surface, request: Request):
        return await while_connected(request, _checked, center.surface_facts, store, body.model_dump())

    @router.post("/images")
    async def upload(request: Request):
        async with uploads.staged(request, store) as path:
            return await while_connected(request, _checked, lambda: center.archive_image(store, path.read_bytes()))

    @router.get("/images/{key}")
    def texture(key: str):
        return FileResponse(_checked(center.images_for, store, [key])[key], media_type="image/png")

    @router.post("/extract")
    async def extract(body: Channel, request: Request):
        return await while_connected(request, _checked, center.extract, store, body.surface.model_dump(), body.slot)

    @router.post("/design")
    async def design(body: Design, request: Request):
        def work():
            facts = center.surface_facts(store, body.surface.model_dump()) if body.surface else None
            sources = [row.model_dump() for row in body.sources]
            images = center.bound_images(store, body.images, sources)
            graph = material_nodes.design(store, body.prompt, body.graph, facts, images, sources=sources)
            return {"graph": graph}
        return await while_connected(request, _checked, work)

    @router.post("/repair")
    async def repair(body: Repair, request: Request):
        def work():
            graph = material_nodes.repair(store, body.graph, center.images_for(store, body.images))
            return {"graph": graph}
        return await while_connected(request, _checked, work)

    @router.post("/bake")
    async def bake(body: Bake, request: Request):
        return await while_connected(request, _checked, center.bake, store, **body.model_dump())

    @router.get("/versions/{key}")
    def source(key: str):
        return _checked(center.version, store, key)

    @router.get("/versions/{key}/{channel}")
    def channel(key: str, channel: str):
        file = _checked(center.source_file, store, key, channel)
        return FileResponse(file, media_type="application/octet-stream" if channel == "blend" else "image/png")

    @router.post("/versions/{key}/accept")
    def accept(key: str):
        return _checked(center.accept, store, key)

    @router.post("/preview")
    async def preview(body: Apply, request: Request):
        return await while_connected(request, _checked, center.preview, store, surface=body.surface.model_dump(),
                                     patch=body.patch, scope=body.scope, version_id=body.versionId,
                                     slots=body.slots, snapshot=body.snapshot)

    @router.get("/edits/{key}/{name}")
    def product(key: str, name: str):
        return FileResponse(_checked(center.edit_file, store, key, name),
                            media_type="model/gltf-binary" if name == "glb" else "application/octet-stream")

    @router.post("/edits/{key}/save")
    def save(key: str, body: Save):
        return _checked(center.commit, store, key, body.name)

    return router
