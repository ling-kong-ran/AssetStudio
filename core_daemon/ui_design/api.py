"""HTTP of the interface workshop: the format, projects, changes, pictures and fonts, drawing, findings, export."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import Field

from .. import engine_projects, ui_vector
from ..i18n import tr
from ..request_body import RequestBody
from ..store import Problem, Store
from . import files, look, measure, schema

LONGEST_SIDE = 8192


class WhichBody(RequestBody):
    projectId: str | None = None


class ProjectBody(RequestBody):
    name: str = Field(min_length=1, max_length=120)
    width: int = Field(ge=16, le=LONGEST_SIDE)
    height: int = Field(ge=16, le=LONGEST_SIDE)
    gameTag: str = Field(default="", max_length=80)


class NamesBody(RequestBody):
    name: str | None = Field(default=None, max_length=120)
    gameTag: str | None = Field(default=None, max_length=80)


class DocumentBody(RequestBody):
    document: dict[str, Any]


class ReplaceBody(WhichBody):
    document: dict[str, Any]


class ChangesBody(WhichBody):
    """Requests that follow each other with the same `step` are undone together: one drag, one word typed."""

    operations: list[dict[str, Any]] = Field(min_length=1)
    step: str | None = Field(default=None, min_length=1, max_length=64)


class ShowBody(WhichBody):
    """Another size, language or state than the artboard's own."""

    artboardId: str
    size: tuple[int, int] | None = None
    locale: str | None = None
    states: dict[str, list[str]] | None = None


class CheckBody(WhichBody):
    artboardIds: list[str] | None = None


class ExportBody(WhichBody):
    format: Literal["unity", "godot", "unreal", "svg", "png", "json"]
    artboardId: str | None = None
    size: tuple[int, int] | None = None
    locale: str | None = None


class SendBody(WhichBody):
    """Without an artboard the whole document is sent."""

    artboardId: str | None = None
    projectPath: str = Field(min_length=1, max_length=1024)
    replaces: str | None = Field(default=None, min_length=1, max_length=160)


def _size(size: tuple[int, int] | None) -> tuple[int, int] | None:
    if size and not all(16 <= side <= LONGEST_SIDE for side in size):
        raise Problem(422, tr("画板的边长要在 {least} 到 {most} 之间", least=16, most=LONGEST_SIDE), code="UI_FORMAT")
    return size


def create_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/ui")

    @router.get("/format")
    def format_():
        return {**schema.for_panels(), "faces": look.faces()}

    @router.get("/state")
    def state(projectId: str | None = Query(default=None), project: str | None = Query(default=None, max_length=64)):
        """The open project, or none when there is none yet."""
        listed = ui_vector.list_projects(store, project=project)
        chosen = projectId or listed["activeProjectId"]
        document = ui_vector.load_document(store, chosen) if chosen else None
        return {"document": document, **listed, **ui_vector.history_status(store, chosen), "notes": ui_vector.conversion_notes(store, document) if document else [],
                "examples": ui_vector.examples()}

    @router.get("/projects")
    def projects(project: str | None = Query(default=None, max_length=64)):
        return ui_vector.list_projects(store, project=project)

    @router.post("/projects")
    def create(body: ProjectBody):
        return ui_vector.create_project(store, name=body.name, width=body.width, height=body.height, game_tag=body.gameTag)

    @router.post("/projects/{project_id}/activate")
    def activate(project_id: str):
        return ui_vector.switch_project(store, project_id)

    @router.post("/projects/{project_id}/duplicate")
    def duplicate(project_id: str, body: NamesBody):
        return ui_vector.duplicate_project(store, project_id, name=body.name)

    @router.patch("/projects/{project_id}")
    def rename(project_id: str, body: NamesBody):
        return ui_vector.rename_project(store, project_id, name=body.name, game_tag=body.gameTag)

    @router.delete("/projects/{project_id}")
    def delete(project_id: str):
        return ui_vector.delete_project(store, project_id)

    @router.post("/examples/{example_id}/open")
    def open_example(example_id: str, body: NamesBody):
        return ui_vector.open_example(store, example_id, name=body.name, game_tag=body.gameTag or "")

    @router.post("/examples/{example_id}/add")
    def add_example(example_id: str, body: WhichBody):
        return ui_vector.add_example(store, example_id, project_id=body.projectId)

    @router.put("/document")
    def replace(body: ReplaceBody):
        return ui_vector.replace_document(store, body.document, project_id=body.projectId)

    @router.post("/documents")
    def add(body: DocumentBody):
        """A document as a new project, whatever project it was exported from."""
        document = {key: value for key, value in body.document.items() if key not in schema.KEPT}
        return {"document": ui_vector.save_document(store, document), **ui_vector.list_projects(store)}

    @router.post("/operations")
    def change(body: ChangesBody):
        return ui_vector.apply_operations(store, body.operations, project_id=body.projectId, step=body.step)

    @router.post("/undo")
    def undo(body: WhichBody):
        return ui_vector.undo_project(store, body.projectId)

    @router.post("/redo")
    def redo(body: WhichBody):
        return ui_vector.redo_project(store, body.projectId)

    @router.post("/files")
    async def add_file(request: Request):
        """The body is the picture or font itself."""
        if int(request.headers.get("content-length") or 0) > files.LARGEST:
            raise Problem(413, tr("文件太大：最多 {n} MB", n=files.LARGEST >> 20), code="UI_FILE")
        return files.keep(store, await request.body())

    @router.get("/files/{file_id}")
    def file(file_id: str):
        place = files.find(store, file_id)
        if place is None:
            raise Problem(404, tr("没有文件 {id}", id=file_id), code="UI_FILE")
        return FileResponse(place, media_type=look.MIMES[place.suffix], headers={"Cache-Control": "private, max-age=31536000, immutable"})

    @router.get("/files/{file_id}/about")
    def about_file(file_id: str):
        """What a picture or font says about itself."""
        place = files.find(store, file_id)
        if place is None:
            raise Problem(404, tr("没有文件 {id}", id=file_id), code="UI_FILE")
        return {"id": file_id, **files.describe(place.read_bytes(), place.suffix)}

    @router.post("/draw")
    def draw(body: ShowBody):
        document = ui_vector.load_document(store, body.projectId)
        return Response(look.draw(store, document, body.artboardId, size=_size(body.size), locale=body.locale, states=body.states), media_type="image/png")

    @router.post("/measure")
    def measured(body: ShowBody):
        document = ui_vector.load_document(store, body.projectId)
        return look.measure(store, document, body.artboardId, size=_size(body.size), locale=body.locale, states=body.states)

    @router.post("/check")
    def check(body: CheckBody):
        """What a player could not read, reach or see, on every size and in every language of the artboards."""
        return {"findings": measure.findings(store, ui_vector.load_document(store, body.projectId), body.artboardIds)}

    @router.post("/export")
    def export(body: ExportBody):
        return ui_vector.export_ui(store, fmt=body.format, artboard_id=body.artboardId, project_id=body.projectId, size=_size(body.size), locale=body.locale)

    @router.post("/send/{target}")
    def send(target: str, body: SendBody):
        """Puts the interface into a game project, or over what an earlier version of it left there. The delivery is called
        projectId, or projectId/artboardId."""
        # The folder comes from the system dialog in the app: remember it, an MCP agent may use only these.
        engine_projects.approve(store, body.projectPath)
        return ui_vector.send_ui(store, target, body.projectPath, artboard_id=body.artboardId, project_id=body.projectId, replaces=body.replaces)

    return router
