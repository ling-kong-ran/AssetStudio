"""HTTP of the effect format: compile for the players, check, and the format itself for the forms of the workshop."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response
from fastapi.concurrency import run_in_threadpool

from ..i18n import tr
from ..request_body import RequestBody
from ..store import Problem
from . import schema
from .compile import compile_design

router = APIRouter()


class DesignBody(RequestBody):
    graph: dict[str, Any]
    color: str | None = None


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
    return {"version": schema.VERSION, "fps": schema.FPS, "maxLayers": schema.MAX_LAYERS, "maxFrames": schema.MAX_FRAMES,
            "eases": schema.EASES, "design": schema.DESIGN, "phase": schema.PHASE, "layer": schema.COMMON, "kinds": schema.KINDS,
            "gases": sorted(schema.gas_names())}
