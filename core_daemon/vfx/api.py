"""HTTP of effects: design, check, compile, textures, engine packages, presets and gas recordings."""

from __future__ import annotations

import io
import json
import re
from typing import Any, Literal

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import Field

from .. import planner, vfx_textures
from ..i18n import tr
from ..request_body import RequestBody
from ..store import Problem
from . import gas, schema
from .compile import compile_design

router = APIRouter()


class DesignBody(RequestBody):
    graph: dict[str, Any]
    color: str | None = None


class PictureBody(RequestBody):
    shows: Literal["reference", "current"]
    seconds: float | None = Field(default=None, ge=0, le=3600)
    image: str


class PlanBody(RequestBody):
    prompt: str
    category: str | None = None
    color: str | None = None
    graph: dict[str, Any] | None = None
    revision: str = ""
    pictures: list[PictureBody] = Field(default_factory=list, max_length=24)
    drawTextures: bool = False


class TextureBody(RequestBody):
    prompt: str
    grid: list[int] | None = Field(default=None, min_length=2, max_length=2)


class TextureImportBody(RequestBody):
    prompt: str
    imagePath: str | None = None
    imageBase64: str | None = None


class PackageBody(RequestBody):
    item: dict[str, Any]
    expectedCredits: int | None = Field(default=None, ge=0, le=10_000_000)


def refusal(exc: schema.SpecError) -> Problem:
    return Problem(422, tr("特效方案不符合格式：{problem}", problem=str(exc)), code="VFX_FORMAT")


def checked(graph: Any) -> dict[str, Any]:
    """A design from outside, or the first thing that is wrong with it."""
    try:
        return schema.validate(graph)
    except schema.SpecError as exc:
        raise refusal(exc) from exc


def report(graph: Any) -> dict[str, Any]:
    """Everything that is wrong with a design, each with its place, or what the compiler had to round."""
    found, notes = schema.problems(graph), []
    if not found:
        try:
            notes = compile_design(graph).header["notes"]
        except schema.SpecError as exc:
            found = [exc]
    return {"ok": not found, "problems": [{"path": p.path, "message": p.message} for p in found], "notes": notes}


@router.post("/production/vfx/compile")
async def compile_effect(body: DesignBody):
    """The tables every player replays, as one binary file."""
    if body.color is not None and not schema.HEX.fullmatch(body.color):
        raise Problem(422, tr("特效颜色需要六位 RGB（#RRGGBB）"))

    def run():
        try:
            return compile_design(body.graph, color=body.color).pack()
        except schema.SpecError as exc:
            raise refusal(exc) from exc

    return Response(await run_in_threadpool(run), media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@router.post("/production/vfx/check")
async def check_effect(body: DesignBody) -> dict[str, Any]:
    return await run_in_threadpool(report, body.graph)


@router.get("/production/vfx/format")
async def effect_format() -> dict[str, Any]:
    """The definitions behind the format, from which the workshop builds its forms."""
    from . import native

    return {"version": schema.VERSION, "fps": schema.FPS, "maxLayers": schema.MAX_LAYERS, "maxFrames": schema.MAX_FRAMES, "maxPoints": schema.MAX_POINTS,
            "eases": schema.EASES, "design": schema.DESIGN, "phase": schema.PHASE, "point": schema.POINT, "layer": schema.COMMON, "kinds": schema.KINDS,
            "gases": sorted(schema.gas_names()), "targets": list(native.TARGETS), "compiled": native.compiled()}


def as_pictures(rows) -> list:
    """Pictures as they arrive, with the labels the sheet shows. `rows` have shows, seconds and image."""
    from .design import Picture

    out = []
    for i, row in enumerate(rows, 1):
        raw = vfx_textures.decode_image_base64(row["image"])
        vfx_textures.read_texture_image(raw)
        when = f"at {row['seconds']:g} s" if row.get("seconds") is not None else str(i)
        out.append(Picture(f"{row['shows'].upper()} {when}", raw))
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


def words(prompt: str, rows, previous) -> str:
    """What is asked for in words. Only a new design with a reference picture can do without any."""
    if not prompt.strip() and (previous is not None or not any(row["shows"] == "reference" for row in rows)):
        raise Problem(422, tr("提示词不能为空"), code="VFX_PLAN")
    return prompt


def moments(path) -> list[dict[str, Any]]:
    """The telling moments of a reference video, as rows for `as_pictures`."""
    from ..flow_media.references import video_frames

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
    """`design.plan` with the errors of the planner as HTTP problems."""
    from .design import plan

    try:
        return plan(store, request.pop("prompt"), **request)
    except planner.PlannerError as exc:
        status = (422 if isinstance(exc, planner.PlannerValidationError) else 503 if isinstance(exc, planner.PlannerUnavailableError)
                  else 504 if isinstance(exc, planner.PlannerTimeoutError) else 502)
        raise Problem(status, exc.user_message, code="VFX_PLAN", extra={"detail": exc.detail} if exc.detail else None) from exc


@router.post("/production/vfx")
async def plan_effect(body: PlanBody, request: Request) -> dict[str, Any]:
    """A new design from words and pictures, or a change of the one given."""
    previous = checked(body.graph) if body.graph is not None else None
    rows = [p.model_dump() for p in body.pictures]
    prompt, pictures = words(body.prompt, rows, previous), as_pictures(rows)
    return await run_in_threadpool(
        planned, request.app.state.store, prompt=prompt, category=body.category, color=body.color, revision=body.revision,
        previous=previous, pictures=pictures, measured=await run_in_threadpool(counted, rows), draw_textures=body.drawTextures)


@router.post("/production/vfx/source")
async def open_source(body: dict[str, Any]) -> dict[str, Any]:
    """An effect file the user opens: its portable fields, checked."""
    from .item import source

    return await run_in_threadpool(source, body)


@router.post("/production/vfx/native/{target}")
async def engine_package(target: str, body: PackageBody, request: Request):
    from .. import paid_export
    from . import native
    from .item import source

    native.check_target(target)
    item = await run_in_threadpool(source, body.item)
    grant = paid_export.authorize_export(request.app.state.store, target=f"vfx_{target}", vfx_items=[body.item],
                                         expected_credits=body.expectedCredits)
    content = await run_in_threadpool(
        native.package, item, target, licence=grant.licence, licence_until=grant.licence_until, account_code=grant.account_code)
    return Response(grant.apply_export_bytes(content, family="vfx"), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="AssetStudio-{target}.zip"'})


@router.post("/vfx/textures/generate")
async def generate_texture(body: TextureBody, request: Request) -> dict[str, Any]:
    texture = await run_in_threadpool(vfx_textures.generate_vfx_texture, request.app.state.store, prompt=body.prompt, grid=body.grid)
    return {k: v for k, v in texture.items() if k != "path"}


@router.post("/vfx/textures/import")
async def import_texture(body: TextureImportBody, request: Request) -> dict[str, Any]:
    texture = await run_in_threadpool(vfx_textures.import_vfx_texture, request.app.state.store, prompt=body.prompt,
                                      image_path=body.imagePath, image_base64=body.imageBase64)
    return {k: v for k, v in texture.items() if k != "path"}


@router.get("/vfx/textures/{texture_id}")
async def get_texture(texture_id: str, request: Request):
    if not re.fullmatch(r"[0-9a-f]{16}", texture_id):
        raise Problem(422, tr("无效的贴图 ID"))
    path = vfx_textures.texture_directory(request.app.state.store) / f"{texture_id}.png"
    if not path.is_file():
        raise Problem(404, tr("找不到指定的贴图"))
    return FileResponse(path, media_type="image/png")


@router.get("/production/vfx/volumes")
def vfx_volume_list() -> dict[str, Any]:
    """Every gas volume the workshop can draw, with whether this account can load it right now (state:
    available, login, offline, licence, locked). The two basic volumes are static files; the rest are
    delivered presets of the family vfx_volume."""
    from .. import vfx_volume
    return {"volumes": vfx_volume.library()}


@router.get("/production/vfx/volumes/{name}")
def vfx_volume_entry(name: str) -> dict[str, Any]:
    """One gas by the name a compiled effect uses. `bundled` ones are static files, of the others /png has the pictures;
    `simulated` ones may first have to be computed then, which takes some seconds on a graphics card."""
    from .. import vfx_volume
    entry = vfx_volume.find(name)
    if entry is None:
        raise Problem(404, tr("没有名为 {name} 的气体录像", name=name[:60]), code="PRESET_NOT_FOUND")
    return {"name": name, "bundled": name in vfx_volume.bundled(), "simulated": gas.known(name) is not None, "entry": entry}


@router.get("/production/vfx/volumes/{name}/png")
def vfx_volume_png(name: str, preview: bool = False) -> Response:
    """The atlas PNG of a simulated volume, or of a delivered one, downloaded when needed and decrypted in memory (never
    written to disk), the way the retargeted motion preview is served. Fails with the preset store's codes unless `preview=True`."""
    from .. import preset_store, vfx_volume
    if gas.known(name):
        return Response(content=gas.png(name), media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})
    entry = vfx_volume.manifest().get(name)
    if entry is not None and "asset" not in entry:
        raise Problem(404, tr("没有这个预设：{asset_id}", asset_id=f"{vfx_volume.FAMILY}.{name[:40]}"), code="PRESET_NOT_FOUND")
    asset = entry["asset"] if entry else f"{vfx_volume.FAMILY}.{name[:40]}"
    data = preset_store.open_preview(asset) if preview else preset_store.open(asset)
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get("/production/vfx/presets")
def vfx_preset_list(refresh: bool = False) -> dict[str, Any]:
    """The VFX library: the cloud catalogue of finished presets for this account, with what each one is now (state:
    ready, download, downloading, locked, offline, online_required, expired, or login when nobody is signed in).
    Public thumbnails come from /production/presets/{assetId}/thumbnail. Live 3D viewport preview is available through
    /production/vfx/presets/{preset_id}/preview (short-lived signed cloud links, previewOnly), while /design and
    export require a grant."""
    from .. import preset_store, vfx_library
    if refresh:
        preset_store.invalidate_catalog()
    return {"presets": vfx_library.presets(), "store": preset_store.status()}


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
