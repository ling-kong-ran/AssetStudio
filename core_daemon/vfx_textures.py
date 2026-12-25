"""Import, generate and archive the pictures an effect uses as patterns."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from pathlib import Path
import struct
from typing import Any
from uuid import uuid4

from PIL import Image, ImageOps

from . import ai
from .image_limits import MAX_FILE_BYTES, MAX_PIXELS
from .i18n import tr
from .references import archive_once
from .store import Problem, Store, default_root


ENTRY_FIELDS = ("textureId", "prompt", "url")
PATTERN_SIDE = 1024  # the longest side of a pattern in an effect
PNG_DATA_URL = "data:image/png;base64,"
# A picture inside a request. A file on this computer may be as large as what the app archives (image_limits).
MAX_TEXTURE_BYTES = 16 * 1024 * 1024
MAX_BASE64_LENGTH = 4 * ((MAX_TEXTURE_BYTES + 2) // 3)


def texture_directory(store: Store | None) -> Path:
    return (store.root if store is not None else default_root()) / "vfx_textures"


def decode_image_base64(value: str) -> bytes:
    if value.startswith("data:"):
        header, sep, value = value.partition(",")
        if not sep or header.lower() not in {
            "data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64"
        }:
            raise Problem(422, "需要 PNG、JPEG 或 WebP 图像的 base64 data URL")
    if not value or len(value) > MAX_BASE64_LENGTH:
        raise Problem(422, "图像为空或超过 16 MiB")
    try:
        raw = base64.b64decode(value, validate=True)
    except ValueError as exc:
        raise Problem(422, "图像 base64 编码无效") from exc
    if len(raw) > MAX_TEXTURE_BYTES:
        raise Problem(422, "图像超过 16 MiB")
    return raw


def read_texture_image(raw_bytes: bytes, formats=("PNG", "JPEG", "WEBP")) -> Image.Image:
    """Verify the container, then decode the first frame within a pixel budget."""
    if not raw_bytes or len(raw_bytes) > MAX_FILE_BYTES:
        raise Problem(422, "图像为空或过大")
    try:
        with io.BytesIO(raw_bytes) as stream, Image.open(stream, formats=formats) as header:
            if header.width * header.height > MAX_PIXELS:
                raise Problem(422, "贴图像素数过大")
            header.verify()
            # Pillow verifies PNG chunks up to IEND but accepts a missing final checksum.
            if header.format == "PNG" and not raw_bytes.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
                raise Problem(422, "PNG 结束块损坏")
        with Image.open(io.BytesIO(raw_bytes), formats=formats) as image:
            return image.copy()
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError, EOFError, struct.error) as exc:
        raise Problem(422, "图像损坏或格式不受支持") from exc


def _encode_png(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    # Imported color profiles or EXIF payloads should not become part of the texture.
    image.info.clear()
    image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def process_texture_bytes(raw_bytes: bytes, *, max_size: int = PATTERN_SIDE) -> tuple[bytes, int, int]:
    """A picture as a pattern: upright, within `max_size`, only its brightness and transparency matter."""
    with read_texture_image(raw_bytes) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA").convert("LA")
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return _encode_png(image), image.width, image.height


def archive_texture_png(store: Store, png_bytes: bytes, *, source: str, prompt: str) -> dict:
    """Keep the picture under its own hash. The answer is an entry of `textures` in a design, plus what the caller shows."""
    with read_texture_image(png_bytes, formats=("PNG",)) as image:
        width, height = image.size
    texture_id = hashlib.sha256(png_bytes).hexdigest()[:16]
    path = texture_directory(store) / f"{texture_id}.png"
    about = {"textureId": texture_id, "prompt": prompt, "width": width, "height": height, "source": source}
    path.parent.mkdir(parents=True, exist_ok=True)
    archive_once(path, png_bytes)
    archive_once(path.with_suffix(".json"), json.dumps(about, ensure_ascii=False).encode("utf-8"))
    return {**about, "path": str(path), "url": data_url(png_bytes)}


def data_url(png_bytes: bytes) -> str:
    return PNG_DATA_URL + base64.b64encode(png_bytes).decode("ascii")


def entry(texture: dict) -> dict:
    """The part of an archived texture a design keeps."""
    return {key: texture[key] for key in ENTRY_FIELDS}


def import_vfx_texture(store: Store, *, image_path: str | None = None, image_base64: str | None = None,
                       prompt: str, source: str = "import") -> dict:
    """`prompt` says what the picture shows; the model that designs reads it, since it never sees the bytes."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise Problem(422, tr("请写一句话说明贴图画的是什么"), code="VFX_TEXTURE")
    if (image_path is None) == (image_base64 is None):
        raise Problem(422, "请提供 imagePath 或 imageBase64 其中之一")
    if image_path is not None:
        path = Path(image_path)
        try:
            if not path.is_file():
                raise Problem(422, "指定的图像文件不存在")
            with path.open("rb") as stream:
                raw = stream.read(MAX_FILE_BYTES + 1)
        except (OSError, ValueError) as exc:
            raise Problem(422, "无法读取指定的图像文件") from exc
    else:
        raw = decode_image_base64(image_base64)
    png, _, _ = process_texture_bytes(raw)
    return archive_texture_png(store, png, source=source, prompt=prompt.strip()[:300])


def texture_prompt(prompt: str, grid: list[int]) -> str:
    """White on black: the brightness of the picture is the pattern, the effect brings the colours."""
    layout = "One centred shape that stays clear of the borders."
    if grid != [1, 1]:
        layout = (f"A flipbook of {grid[0]} columns and {grid[1]} rows with equal square cells and no lines between them. "
                  "The cells show one motion from first to last, read left to right and top to bottom, each shape centred in its cell.")
    return ("One square greyscale picture for a game effect: white and grey shapes on pure black, no colour, no text, "
            f"no frame, no background scene. {layout} " + json.dumps({"brief": prompt}, ensure_ascii=False))


def nobody_draws(ctx: Any, count: int) -> Problem | None:
    """Why `count` textures cannot be drawn now, None when there is somebody to ask. Nothing takes the place of a picture: the work stops
    and goes on once there is somebody."""
    why = ai.who(ctx).missing.get("draws")
    return why and Problem(why.status, tr("方案里有 {n} 张贴图要由图像模型来画，现在画不了：{reason}", n=count, reason=str(why)), code=why.code)


def draw(ctx: Any, prompt: str, grid: list[int], *, task: str) -> dict:
    """The pattern `prompt` from whoever draws, in the archive. A step of a run gets the finished picture `task` again. `warning`: it came
    out smaller than asked for, and the pattern is smaller for that reason."""
    drawn = ai.draw(ctx, texture_prompt(prompt, grid), task=task, check=process_texture_bytes)
    png, width, height = drawn.checked
    texture = archive_texture_png(ctx.store, png, source=drawn.by.id, prompt=prompt)
    if drawn.warning and max(width, height) < PATTERN_SIDE:
        texture["warning"] = drawn.warning
    return texture


def generate_vfx_texture(store: Store, *, prompt: str, grid: list[int] | None = None) -> dict:
    """A texture that a person or an agent orders by itself. Each order is a new picture."""
    from .planner import PlannerValidationError, validate_prompt

    try:
        prompt = validate_prompt(prompt)
    except PlannerValidationError as exc:
        raise Problem(422, exc.user_message) from exc
    return draw(ai.here(store), prompt, grid or [1, 1], task=f"vfx-texture:{uuid4().hex}")


def with_pictures(store: Store, graph: Any) -> Any:
    """A design whose textures are named by `textureId`, with their bytes from the archive."""
    textures = graph.get("textures") if isinstance(graph, dict) else None
    if not isinstance(textures, dict):
        return graph
    filled = {}
    for name, entry in textures.items():
        if isinstance(entry, dict) and "url" not in entry and "textureId" in entry:
            ident = entry["textureId"]
            path = texture_directory(store) / f"{ident}.png"
            if not isinstance(ident, str) or not re.fullmatch(r"[0-9a-f]{16}", ident) or not path.is_file():
                raise Problem(404, tr("找不到指定的贴图"), code="VFX_TEXTURE", extra={"texture": name})
            entry = {**entry, "url": data_url(path.read_bytes())}
        filled[name] = entry
    return {**graph, "textures": filled}


def grid_of(graph: dict, name: str) -> list[int]:
    """The flipbook layout the layers that draw a texture ask for."""
    grids = {tuple(mask["grid"]) for layer in graph["layers"] for mask in [(layer.get("look") or {}).get("mask") or {}]
             if mask.get("type") == "image" and mask["texture"] == name}
    if len(grids) != 1:
        raise Problem(422, tr("贴图 {name} 需要恰好一种帧格布局，现在是 {grids}", name=name, grids=sorted(grids)), code="VFX_TEXTURE")
    return list(grids.pop())
