"""Import, generate and archive the PNGs used by workspace VFX layers."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from pathlib import Path
import struct
from typing import Literal

import numpy as np
from PIL import Image, ImageChops, ImageOps

from .flow_media.references import archive_once
from .image_limits import MAX_FILE_BYTES, MAX_PIXELS
from .store import Problem, Store, default_root


# Layers of a layered design (form0 .. form9, core_daemon/vfx_design.py).
LayerId = Literal["form0", "form1", "form2", "form3", "form4", "form5", "form6", "form7", "form8", "form9"]
LAYER_IDS = tuple(f"form{i}" for i in range(10))
LAYER_TEXTURE_FIELDS = ("url", "textureId", "label", "strength", "tile", "alphaFromLuma")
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


def process_texture_bytes(raw_bytes: bytes, *, max_size: int = 512,
                          alpha_from_luma: bool = True, feather_radial: bool = False) -> tuple[bytes, int, int]:
    if type(max_size) is not int or max_size < 1:
        raise Problem(422, "贴图尺寸必须是正整数")
    with read_texture_image(raw_bytes) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    # Check before resampling, so even a small authored cutout is preserved.
    alpha_min, alpha_max = image.getchannel("A").getextrema()
    use_luma = alpha_from_luma and alpha_min == alpha_max and alpha_min > 245
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    if use_luma:
        red, green, blue, alpha = image.split()
        peak = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        mask = peak.point([round(255 * (max(0, v - 6) / 249) ** 0.82) for v in range(256)])
        image.putalpha(ImageChops.multiply(alpha, mask))
    if feather_radial:
        y, x = np.ogrid[:image.height, :image.width]
        radius = np.hypot((2 * x - image.width + 1) / max(1, image.width - 1),
                          (2 * y - image.height + 1) / max(1, image.height - 1))
        fade = np.clip((1 - radius) / 0.3, 0, 1)
        mask = np.rint(255 * fade * fade * (3 - 2 * fade)).astype(np.uint8)
        image.putalpha(ImageChops.multiply(image.getchannel("A"), Image.fromarray(mask)))
    return _encode_png(image), image.width, image.height


def _validate_layer_settings(layer_id: str, strength: float, tile: float) -> None:
    if layer_id not in LAYER_IDS:
        raise Problem(422, "无效的特效图层")
    if not math.isfinite(strength) or strength < 0 or not math.isfinite(tile) or tile <= 0:
        raise Problem(422, "贴图强度须为非负有限数，平铺比例须为正有限数")


def archive_texture_png(store: Store, png_bytes: bytes, *, label: str, layer_id: str,
                        alpha_from_luma: bool = True, strength: float = 1.0, tile: float = 1.0,
                        source: str = "agent", prompt: str | None = None) -> dict:
    _validate_layer_settings(layer_id, strength, tile)
    with read_texture_image(png_bytes, formats=("PNG",)) as image:
        width, height = image.size
    texture_id = hashlib.sha256(png_bytes).hexdigest()[:16]
    path = texture_directory(store) / f"{texture_id}.png"
    metadata = {"textureId": texture_id, "label": label, "strength": strength, "tile": tile,
                "alphaFromLuma": alpha_from_luma, "width": width, "height": height,
                "source": source, "path": str(path)}
    provenance = {**metadata, "layerId": layer_id}
    if prompt is not None:
        provenance["prompt"] = prompt
    path.parent.mkdir(parents=True, exist_ok=True)
    archive_once(path, png_bytes)
    archive_once(path.with_suffix(".json"), json.dumps(provenance, ensure_ascii=False).encode("utf-8"))
    return {**metadata, "url": PNG_DATA_URL + base64.b64encode(png_bytes).decode("ascii")}


def import_vfx_texture(store: Store, *, image_path: str | None = None, image_base64: str | None = None,
                       layer_id: str = "form0", label: str | None = None, alpha_from_luma: bool = True,
                       strength: float = 1.0, tile: float = 1.0, source: str = "agent") -> dict:
    _validate_layer_settings(layer_id, strength, tile)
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
        label = label or path.stem
    else:
        raw = decode_image_base64(image_base64)
    png, _, _ = process_texture_bytes(raw, alpha_from_luma=alpha_from_luma)
    return archive_texture_png(store, png, label=label or "导入贴图", layer_id=layer_id,
                               alpha_from_luma=alpha_from_luma, strength=strength, tile=tile, source=source)


def texture_prompt(prompt: str, kind: str | None, layer_id: str, color: str | None, alpha_from_luma: bool) -> str:
    surface = ("Isolate the artwork on pure black. Luminance becomes opacity."
               if alpha_from_luma else "Fill the square with seamless tileable albedo.")
    spec = {k: v for k, v in {"layer": layer_id, "kind": kind, "color": color, "brief": prompt}.items() if v}
    return (f"One square game texture. {surface} No labels, mockup, text or rendered scene. "
            + json.dumps(spec, ensure_ascii=False))


def generate_vfx_texture(store: Store, *, prompt: str, kind: str | None = None, layer_id: str = "form0",
                         color: str | None = None, alpha_from_luma: bool = True, strength: float = 1.0,
                         tile: float = 1.0, size: int = 512, media_task: str | None = None,
                         reference_paths: tuple[Path,...] = (), channel: str | None = None) -> dict:
    from .planner import PlannerValidationError, validate_hex_color, validate_prompt

    _validate_layer_settings(layer_id, strength, tile)
    try:
        prompt = validate_prompt(prompt)
        if color is not None:
            color = validate_hex_color(color)
    except PlannerValidationError as exc:
        raise Problem(422, exc.user_message) from exc
    if type(size) is not int or not 1 <= size <= 2048:
        raise Problem(422, "生成贴图的边长须为 1 至 2048 像素")
    from . import media as shared_media

    directive = texture_prompt(prompt, kind, layer_id, color, alpha_from_luma)
    result = shared_media.configured_image(store, directive, reference_paths, task=media_task, expected=channel)
    media = result.get("media")
    png, _, _ = process_texture_bytes(result["imageBytes"], max_size=size, alpha_from_luma=alpha_from_luma)
    source = result["source"]
    result = archive_texture_png(store, png, label=prompt[:80], layer_id=layer_id,
                                 alpha_from_luma=alpha_from_luma, strength=strength, tile=tile,
                                 source=source, prompt=prompt)
    if media is not None:
        result["media"] = media
    return result
