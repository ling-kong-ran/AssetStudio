"""Photograph the actual glTF with the model viewer's lights, surfaces and inspection cameras."""
from __future__ import annotations

import base64
from contextlib import closing
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from ... import fidelity, headless
from ...i18n import tr
from ...store import Problem

_viewport = headless.Browser("model-inspection")


def _answer(path: Path):
    def route(reply):
        request = reply.request
        if request.method == "GET":
            if request.url == headless.ORIGIN + "/":
                return reply.fulfill(content_type="text/html", body="<!doctype html><meta charset=utf-8><body></body>")
            if request.url == headless.ORIGIN + "/source.glb":
                return headless.serve_bytes(reply, path, "model/gltf-binary")
        return reply.abort()

    return route


def _image(value, size):
    prefix = "data:image/png;base64,"
    if not isinstance(value, str) or not value.startswith(prefix):
        raise ValueError("missing PNG")
    with Image.open(BytesIO(base64.b64decode(value[len(prefix):], validate=True))) as image:
        if image.format != "PNG" or image.size != (size, size):
            raise ValueError("unexpected image size or format")
        return np.asarray(image.convert("RGB"))


def _indices(value, size):
    """Bottom-up single-sample RGBA8. The four unmodified channels encode a little-endian surface ID."""
    prefix = "data:application/octet-stream;base64,"
    if not isinstance(value, str) or not value.startswith(prefix):
        raise ValueError("missing viewer surface IDs")
    packed = base64.b64decode(value[len(prefix):], validate=True)
    return np.frombuffer(packed, dtype="<u4").reshape(size, size)[::-1]


def capture(ctx, path: Path, mesh: int | None, digest: str, projections: dict, size: int, *,
            locator=None, detail=False):
    frames, materials = {}, []
    for view, frame, materials in _frames(ctx, path, mesh, digest, projections.items(), size,
                                          locator=locator, detail=detail):
        frames[view] = frame
    return frames, materials


def light_pair(ctx, part, cameras, folder, size):
    """Hold the GLB and camera constant across the viewer's two inspection lights."""
    shots = {(view, mode): {**camera, "lighting": mode} for view, camera in cameras.items()
             for mode in ("studio", "soft")}
    frames, _ = capture(ctx, Path(part["glbPath"]), None, part["sha256"], shots, size)
    rows = []
    for view in cameras:
        bright, soft = frames[view, "studio"], frames[view, "soft"]
        if not np.array_equal(bright[1], soft[1]):
            raise Problem(422, tr("模型材质视图 {view} 不完整。{why}", view=view, why="coverage mismatch"),
                          code="MODEL_RENDER")
        rows.append((view, bright[0], soft[0], "viewer PBR: studio / soft"))
    path = folder / "current_lighting.png"
    fidelity._compose_sheet(rows, path, tile=size)
    return path


def fitted_camera(camera):
    """Match the square Blender sensor. The viewer and GLB are Y up, Blender is Z up."""
    from . import blockout

    projection = blockout.concept_projection(camera)
    if (not projection or camera.get("azimuthDeg") is None or camera.get("elevationDeg") is None
            or camera.get("roll")):
        return None
    _, up, eye = blockout._basis(camera["azimuthDeg"], camera["elevationDeg"])
    return {"center": camera["target"], "eye": eye.tolist(), "up": up.tolist(),
            "perspective": {k: projection[k] for k in ("distance", "focal", "shiftX", "shiftY")}}


def fitted_image(ctx, path, digest, camera, folder, size):
    """A registered photograph of the actual GLB, with the workshop's environment and tone mapping."""
    projection = fitted_camera(camera)
    if projection is None:
        return None
    frames, _ = capture(ctx, path, None, digest, {"viewerPbr": projection}, size)
    picture = folder / "viewerPbr.png"
    Image.fromarray(frames["viewerPbr"][0]).save(picture)
    return picture


def orthographic(scene, pose):
    """Use the same orthographic centre, scale and upright direction as Inspector.project."""
    from ...quality_render import PAD, SIZE

    return {"center": pose.centre.tolist(), "eye": pose.basis[:, 2].tolist(),
            "up": (-pose.basis[:, 1]).tolist(), "span": pose.span / (1 - 2 * PAD / SIZE),
            "depth": float(scene.radius)}


def turntable(ctx, path, digest, scene, poses, size):
    cameras = ((str(i), orthographic(scene, p)) for i, p in enumerate(poses))
    with closing(_frames(ctx, path, None, digest, cameras, size, orbit=True)) as stream:
        for _, (colour, _, _), _ in stream:
            yield Image.fromarray(colour)


def _frames(ctx, path, mesh, digest, projections, size, *, locator=None, detail=False, orbit=False):
    """The page checks the digest of the very bytes it parses, even if the source changed in the queue."""
    opening = {"mesh": mesh, "size": size, "sha256": digest}
    if locator is not None:
        opening["locator"] = [{key: row[key] for key in ("node", "material", "index")}
                              for row in locator.rows.values()]
    with headless.viewport(_viewport, "model", _answer(path), "ModelPage.open", opening, ctx.check_cancelled,
                           code="MODEL_RENDER", missing=tr("缺少画面渲染组件")) as run:
        materials = run(lambda page: headless.ask(page, "()=>view.materials", None))
        if not isinstance(materials, list) or not materials or not all(isinstance(item, dict) and item for item in materials):
            raise Problem(422, tr("模型缺少可查看的材质"), code="MODEL_RENDER")
        through = any(item.get("blended") or item.get("alphaTest", 0) > 0 or item.get("transmission", 0) > 0
                      for item in materials)
        for view, camera in projections:
            ctx.check_cancelled()
            request = {**camera, "orbit": True} if orbit else camera
            result = run(lambda page: headless.ask(page, "i=>view.draw(i)", request))
            try:
                solid = _image(result["solid"], size)[:, :, 0] > 127
                if not solid.any():
                    raise ValueError("empty model coverage")
                if locator is not None:
                    locator.mark("detail_" + view if detail else view, _indices(result["locator"], size))
                frame = (_image(result["color"], size), solid,
                         _image(result["transmission"], size) if through and not orbit else None)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise Problem(422, tr("模型材质视图 {view} 不完整。{why}", view=view, why=str(exc)),
                              code="MODEL_RENDER") from exc
            yield view, frame, materials
