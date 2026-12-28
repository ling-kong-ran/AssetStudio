"""Photograph the actual glTF with the model viewer's lights, surfaces and orthographic camera."""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from ... import headless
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
    """The page checks the digest of the very bytes it parses, even if the source changed in the queue."""
    opening = {"mesh": mesh, "size": size, "sha256": digest}
    if locator is not None:
        opening["locator"] = [{key: row[key] for key in ("node", "material", "index")}
                              for row in locator.rows.values()]
    frames = {}
    with headless.viewport(_viewport, "model", _answer(path), "ModelPage.open", opening, ctx.check_cancelled,
                           code="MODEL_RENDER", missing=tr("缺少画面渲染组件")) as run:
        materials = run(lambda page: headless.ask(page, "()=>view.materials", None))
        if not isinstance(materials, list) or not materials or not all(isinstance(item, dict) and item for item in materials):
            raise Problem(422, tr("模型缺少可查看的材质"), code="MODEL_RENDER")
        through = any(item.get("blended") or item.get("alphaTest", 0) > 0 or item.get("transmission", 0) > 0
                      for item in materials)
        for view, camera in projections.items():
            result = run(lambda page: headless.ask(page, "i=>view.draw(i)", camera))
            try:
                solid = _image(result["solid"], size)[:, :, 0] > 127
                if not solid.any():
                    raise ValueError("empty model coverage")
                if locator is not None:
                    locator.mark("detail_" + view if detail else view, _indices(result["locator"], size))
                frames[view] = (_image(result["color"], size), solid,
                                _image(result["transmission"], size) if through else None)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise Problem(422, tr("模型材质视图 {view} 不完整。{why}", view=view, why=str(exc)),
                              code="MODEL_RENDER") from exc
    return frames, materials
