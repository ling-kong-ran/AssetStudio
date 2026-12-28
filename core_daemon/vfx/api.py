"""HTTP of effects: design, check, compile, textures, engine packages, presets and gas recordings."""

from __future__ import annotations

import io
import json
import re
from typing import Any, Literal

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import Field, StrictBool

from .. import input_checks, vfx_textures
from ..formats import HEX, plain
from ..i18n import tr
from ..request_body import RequestBody
from ..store import Problem
from . import gas, images, meshes, schema
from .compile import compile_design

router = APIRouter()


class DesignBody(RequestBody):
    graph: dict[str, Any]
    color: str | None = None


class CheckBody(DesignBody):
    # A portability check must still fail without the original files. Only editing resolves new ids.
    attachMeshes: bool = False


class PatternBody(DesignBody):
    patterns: list[dict[str, Any]]


class PictureBody(RequestBody):
    shows: Literal["reference", "current"]
    seconds: float | None = Field(default=None, ge=0)
    image: str


class PlanBody(RequestBody):
    prompt: str
    category: str | None = None
    color: str | None = None
    graph: dict[str, Any] | None = None
    revision: str = ""
    pictures: list[PictureBody] = Field(default_factory=list)


class TextureBody(RequestBody):
    """`layers`: the layers of a design that use the texture `name`, whoever paints is told what it is laid on; without
    them it is shown as it is, as on sprites and surfaces. `attachments`: uploaded pictures and videos that show what is wanted. `soFar`: the picture that the new one is
    to replace, as a data URL."""

    prompt: str
    name: str = ""
    layers: list[dict[str, Any]] = Field(default_factory=list)
    attachments: list[dict[str, Any]] | None = None
    soFar: str | None = None
    rgba: StrictBool = False


class TextureImportBody(RequestBody):
    prompt: str
    rgba: StrictBool = False
    imagePath: str | None = None
    imageBase64: str | None = None


class PackageBody(RequestBody):
    item: dict[str, Any]


class SendBody(PackageBody):
    projectPath: str = Field(min_length=1)
    replaces: str | None = Field(default=None, min_length=1)


def refusal(exc: schema.SpecError) -> Problem:
    return Problem(422, tr("特效方案不符合格式：{problem}", problem=str(exc)), code="VFX_FORMAT")


def with_assets(store, graph):
    """Freeze models and textures selected by id before a design enters an editor or a workflow."""
    try:
        return meshes.attached(store, vfx_textures.with_pictures(store, graph))
    except schema.SpecError as exc:
        raise refusal(exc) from exc


def checked(graph: Any) -> dict[str, Any]:
    """A design from outside, or the first thing that is wrong with it."""
    try:
        return schema.validate(graph)
    except schema.SpecError as exc:
        raise refusal(exc) from exc


def described(graph: Any) -> tuple[Any, list[schema.SpecError]]:
    """A design from outside whose textures may still have to be drawn, with something in their place, and what is wrong with it. Nobody
    here has the references that a place of one could be in."""
    from . import cutout, design

    if not isinstance(graph, dict):
        return graph, schema.problems(graph)
    out = design.with_blanks(graph)
    return out, [*schema.problems(out), *cutout.problems(design.undrawn(graph), None)]


def report(graph: Any, found: list[schema.SpecError] | None = None) -> dict[str, Any]:
    """Everything that is wrong with a design, each with its place, or what the compiler had to round. `found`: what is known to be wrong."""
    found, notes = schema.problems(graph) if found is None else found, []
    if not found:
        try:
            notes = compile_design(graph).header["notes"]
        except schema.SpecError as exc:
            found = [exc]
    return {"ok": not found, "problems": [{"path": p.path, "message": p.message} for p in found], "notes": notes}


def _compiled(body: DesignBody):
    if body.color is not None and not HEX.fullmatch(body.color):
        raise Problem(422, tr("特效颜色需要六位 RGB（#RRGGBB）"))
    return compile_design(body.graph, color=body.color)


@router.post("/production/vfx/compile")
async def compile_effect(body: DesignBody):
    """The tables every player replays, as one binary file."""
    def run():
        try:
            return _compiled(body).pack()
        except schema.SpecError as exc:
            raise refusal(exc) from exc

    return Response(await run_in_threadpool(run), media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@router.post("/production/vfx/patterns")
async def pattern_views(body: PatternBody):
    """The same baked channels that a designer can inspect during prototyping."""
    def run():
        try:
            compiled = _compiled(body)
            return [{"url": vfx_textures.data_url(png), **facts,
                     "paths": [{**detail, "url": vfx_textures.data_url(view)} for detail, view in paths]}
                    for facts, png, paths in images.patterns(compiled, body.patterns, graph=body.graph)]
        except schema.SpecError as exc:
            raise refusal(exc) from exc

    return await run_in_threadpool(run)


@router.post("/production/vfx/check")
async def check_effect(body: CheckBody, request: Request) -> dict[str, Any]:
    if not body.attachMeshes:
        return await run_in_threadpool(report, body.graph)

    def edit():
        graph = body.graph
        try:
            frozen = meshes.attached(request.app.state.store, graph)
        except schema.SpecError as exc:
            return report(graph, [exc])
        result = report(frozen)
        if result["ok"]:
            # Do not send the same buffers back on each edit. Undo holds the old graph.
            target = dict(frozen)
            meshes.include(frozen, target)
            kept, owned = target.get("meshes", {}), graph.get("meshes", {})
            result.update(addedMeshes={k: v for k, v in kept.items() if k not in owned or owned[k] != v},
                          removedMeshes=[k for k in owned if k not in kept])
        return result

    return await run_in_threadpool(edit)


@router.get("/production/vfx/format")
async def effect_format() -> dict[str, Any]:
    """The definitions behind the format, from which the workshop builds its forms."""
    from . import native

    return {"version": schema.VERSION, "fps": schema.FPS, "maxFrames": schema.longest(),
            **plain({"eases": schema.EASES, "design": schema.DESIGN, "phase": schema.PHASE, "point": schema.POINT, "body": schema.BODY, "layer": schema.COMMON, "kinds": schema.KINDS}),
            "targets": list(native.TARGETS), "compiled": native.compiled()}


def as_pictures(rows) -> list:
    """Pictures as they arrive, with the labels the sheet shows. `rows` have shows, seconds and image."""
    from ..designing import Picture

    out = []
    for i, row in enumerate(rows, 1):
        raw = vfx_textures.decode_image_base64(row["image"])
        vfx_textures.read_texture_image(raw)
        moment = row.get("seconds") is not None
        out.append(Picture(f"{row['shows'].upper()} " + (f"at {row['seconds']:g} s" if moment else str(i)), raw, row["shows"] if moment else ""))
    return out


def counted(rows) -> list[dict[str, Any]]:
    """The moments among the pictures in numbers, the reference and the current state of one moment in one row."""
    from PIL import Image

    from . import measure

    moments: dict[float, dict[str, Any]] = {}
    for row in rows:
        if row.get("seconds") is not None:
            with Image.open(io.BytesIO(vfx_textures.decode_image_base64(row["image"]))) as image:
                moments.setdefault(row["seconds"], {"seconds": row["seconds"]})[row["shows"]] = measure.picture(image)
    return list(moments.values())


def looks_now(graph: dict[str, Any], rows: list[dict[str, Any]], check_cancelled=lambda: None) -> tuple[list[dict[str, Any]], list[str]]:
    """Rows for `as_pictures` that show how a checked design looks now, for the model that is to change it, unless `rows` show that
    already. And in words why nothing of it can be shown: there is no picture of a design while one of its gases is missing."""
    from . import design, review

    if any(row["shows"] == "current" for row in rows):
        return [], []
    try:
        if design.to_simulate(graph):
            return [], [tr("模型没有看到这个特效现在的样子：它的气体还没有在这台电脑上模拟")]
        return [{"shows": "current", "seconds": seconds, "image": vfx_textures.data_url(png)}
                for seconds, png in review.moments(compile_design(graph), check_cancelled)], []
    except schema.SpecError as exc:
        raise refusal(exc) from exc


def words(prompt: str, rows, previous) -> str:
    """What is asked for in words. Only a new design with a reference picture can do without any."""
    if not prompt.strip() and (previous is not None or not any(row["shows"] == "reference" for row in rows)):
        raise Problem(422, tr("提示词不能为空"), code="VFX_PLAN")
    return prompt


def moments(path) -> list[dict[str, Any]]:
    """The telling moments of a reference video, as rows for `as_pictures`."""
    from ..references import video_frames

    found = video_frames(path)
    if found is None:
        raise Problem(422, tr("无法打开或解码视频文件：{video_path}", video_path=str(path)), code="MEDIA_REFERENCE")
    rows = []
    for seconds, image in found:
        data = io.BytesIO()
        image.thumbnail((1280, 1280))
        image.save(data, "PNG")
        rows.append({"seconds": seconds, "image": vfx_textures.data_url(data.getvalue())})
    return rows


def planned(store, **request) -> dict[str, Any]:
    """`design.plan`, and what does not fit is an HTTP problem too."""
    from .design import plan

    try:
        return plan(store, request.pop("prompt"), **request)
    except input_checks.InputError as exc:
        raise Problem(422, exc.user_message, code="VFX_PLAN", extra={"detail": exc.detail} if exc.detail else None) from exc


@router.post("/production/vfx")
async def plan_effect(body: PlanBody, request: Request) -> dict[str, Any]:
    """A new design from words and pictures, or a change of the one given, and the textures of it that are still to be drawn."""
    from .design import missing_textures, unsimulated

    previous = checked(await run_in_threadpool(with_assets, request.app.state.store, body.graph)) if body.graph is not None else None
    rows, unseen = [p.model_dump() for p in body.pictures], []
    if previous is not None:
        now, unseen = await run_in_threadpool(looks_now, previous, rows)
        rows += now
    prompt, pictures = words(body.prompt, rows, previous), as_pictures(rows)
    out = await run_in_threadpool(
        planned, request.app.state.store, prompt=prompt, category=body.category, color=body.color, revision=body.revision,
        previous=previous, pictures=pictures, counted={"measured": await run_in_threadpool(counted, rows)})
    return {**out, "notices": [*unseen, *out["notices"], *await run_in_threadpool(unsimulated, out["graph"])], "texturesToDraw": missing_textures(out["graph"])}


@router.post("/production/vfx/source")
async def open_source(body: dict[str, Any]) -> dict[str, Any]:
    """An effect file the user opens: its portable fields, checked. The design of a paid effect lies in it sealed and is
    opened with the account's own leave; `originPreset` says that it is one, and has to stay with it."""
    from .item import from_file, source

    return await run_in_threadpool(lambda: source(from_file(body)))


@router.post("/production/vfx/native/{target}")
async def engine_package(target: str, body: PackageBody, request: Request):
    from ..presets import paid_export
    from . import native
    from .item import source

    native.check_target(target)
    item = await run_in_threadpool(source, body.item)
    native.check_ported(item["graph"])
    grant = paid_export.authorize_export(request.app.state.store, target=f"vfx_{target}", vfx_items=[body.item])
    content = await run_in_threadpool(native.package, item, target, account_code=grant.account_code)
    return Response(grant.apply_export_bytes(content, family="vfx"), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="AssetStudio-{target}.zip"'})


@router.post("/production/vfx/send/{target}")
async def send_to_project(target: str, body: SendBody, request: Request) -> dict[str, Any]:
    """Puts the effect into a game project, or over what an earlier version of it left there. `item.id` says which effect it is."""
    from .. import engine_projects
    from ..presets import paid_export
    from . import native
    from .item import source

    native.check_target(target)
    item, ident, store = await run_in_threadpool(source, body.item), body.item.get("id"), request.app.state.store
    if not isinstance(ident, str) or not ident:
        raise Problem(422, tr("{where} 缺少 {field}。", where=tr("特效"), field="id"), code="VFX_FORMAT")
    native.check_ported(item["graph"])
    # The folder comes from the system dialog in the app: remember it, an MCP agent may use only these.
    engine_projects.approve(store, body.projectPath)
    await run_in_threadpool(native.check_can_send, store, target, body.projectPath)
    grant = paid_export.authorize_export(store, target=f"vfx_{target}", vfx_items=[body.item])
    return await run_in_threadpool(native.send, store, item, target, body.projectPath, grant, ident=ident, replaces=body.replaces)


@router.post("/vfx/textures/generate")
async def generate_texture(body: TextureBody, request: Request) -> dict[str, Any]:
    so_far = None if body.soFar is None else vfx_textures.decode_image_base64(body.soFar)
    grid, on = vfx_textures.asked_of(body.layers, body.name) if body.layers else ([1, 1], [vfx_textures.CARD])
    texture = await run_in_threadpool(vfx_textures.generate_vfx_texture, request.app.state.store, prompt=body.prompt, grid=grid, on=on,
                                      attachments=body.attachments, so_far=so_far, rgba=body.rgba)
    return {k: v for k, v in texture.items() if k != "path"}


@router.post("/vfx/textures/import")
async def import_texture(body: TextureImportBody, request: Request) -> dict[str, Any]:
    texture = await run_in_threadpool(vfx_textures.import_vfx_texture, request.app.state.store, prompt=body.prompt,
                                      image_path=body.imagePath, image_base64=body.imageBase64, rgba=body.rgba)
    return {k: v for k, v in texture.items() if k != "path"}


@router.get("/vfx/textures/{texture_id}")
async def get_texture(texture_id: str, request: Request):
    if not re.fullmatch(r"[0-9a-f]{16}", texture_id):
        raise Problem(422, tr("无效的贴图 ID"))
    path = vfx_textures.texture_directory(request.app.state.store) / f"{texture_id}.png"
    if not path.is_file():
        raise Problem(404, tr("找不到指定的贴图"))
    return FileResponse(path, media_type="image/png")


@router.get("/production/vfx/gas/{name}")
def vfx_gas_entry(name: str) -> dict[str, Any]:
    """The gas a compiled effect names. Its pictures (/png) may first have to be computed, which takes some seconds on a graphics card."""
    return {"name": name, "entry": _gas(name)}


@router.get("/production/vfx/gas/{name}/png")
def vfx_gas_png(name: str) -> Response:
    _gas(name)
    return Response(content=gas.png(name), media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})


def _gas(name: str) -> dict[str, Any]:
    entry = gas.known(name)
    if entry is None:
        raise Problem(404, tr("没有名为 {name} 的气体录像", name=name), code="VFX_GAS_UNKNOWN")
    return entry


@router.get("/production/vfx/presets/{preset_id}/preview")
def vfx_preset_preview(preset_id: str) -> Response:
    """Live 3D viewport preview of a VFX preset without requiring login; marks `previewOnly` when unentitled so export
    and save remain strictly gated."""
    from .. import vfx_library
    body = json.dumps(vfx_library.preview_design(preset_id), ensure_ascii=False, separators=(",", ":"))
    return Response(content=body, media_type="application/json", headers={"Cache-Control": "no-store"})


@router.get("/production/vfx/presets/{preset_id}/design")
def vfx_preset_design(preset_id: str) -> Response:
    """The design of a preset, fetched through the preset store and decrypted in memory (never written to disk as a
    preset): the answer is the scene data of a placed effect. Fails with the store's codes (AUTH_REQUIRED, NOT_ENTITLED,
    OFFLINE_NOT_CACHED, LICENCE_EXPIRED)."""
    from .. import vfx_library
    body = json.dumps(vfx_library.design(preset_id), ensure_ascii=False, separators=(",", ":"))
    return Response(content=body, media_type="application/json", headers={"Cache-Control": "no-store"})
