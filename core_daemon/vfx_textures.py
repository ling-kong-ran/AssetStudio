"""Import, generate and archive the pictures an effect uses as patterns."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from pathlib import Path
import struct
import tempfile
from typing import Any, Sequence
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from . import ai, blender, designing
from .const import const
from .i18n import tr
from .references import archive_once, open_picture, workshop_pictures
from .store import Problem, Store, default_root


ENTRY_FIELDS = ("textureId", "prompt", "url")
PNG_DATA_URL = "data:image/png;base64,"


def texture_directory(store: Store | None) -> Path:
    return (store.root if store is not None else default_root()) / "vfx_textures"


def decode_image_base64(value: str) -> bytes:
    if value.startswith("data:"):
        header, sep, value = value.partition(",")
        if not sep or header.lower() not in {
            "data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64"
        }:
            raise Problem(422, tr("需要 PNG、JPEG 或 WebP 图像的 base64 data URL"))
    if not value:
        raise Problem(422, tr("图片是空的"))
    try:
        return base64.b64decode(value, validate=True)
    except ValueError as exc:
        raise Problem(422, tr("图像 base64 编码无效")) from exc


def read_texture_image(raw_bytes: bytes, formats=("PNG", "JPEG", "WEBP")) -> Image.Image:
    """Verify the container, then decode the first frame."""
    if not raw_bytes:
        raise Problem(422, tr("图片是空的"))
    try:
        with io.BytesIO(raw_bytes) as stream, open_picture(stream, list(formats)) as header:
            header.verify()
            # Pillow verifies PNG chunks up to IEND but accepts a missing final checksum.
            if header.format == "PNG" and not raw_bytes.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"):
                raise Problem(422, tr("这张 PNG 不完整，缺少结尾，请重新导出"))
        with Image.open(io.BytesIO(raw_bytes), formats=formats) as image:
            return image.copy()
    except (OSError, SyntaxError, ValueError, EOFError, struct.error) as exc:
        raise Problem(422, tr("这张图片读不出来：它已经损坏，或者不是 {formats}", formats="、".join(formats))) from exc


def _encode_png(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    # Imported color profiles or EXIF payloads should not become part of the texture.
    image.info.clear()
    image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def process_texture_bytes(raw_bytes: bytes, *, max_size: int | None = None, rgba: bool = False) -> tuple[bytes, int, int]:
    """Keep the channels the design reads, including the alpha of an indexed or grayscale picture."""
    if type(rgba) is not bool:
        raise Problem(422, tr("rgba 需要布尔值"), code="VFX_TEXTURE")
    with read_texture_image(raw_bytes) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        # An existing grayscale+alpha PNG already contains every channel it can supply. Expanding it on reimport
        # would change the content id and sever the link to its original cutout and drawing instructions.
        if not rgba or source.mode == "LA":
            image = image.convert("LA")
    size = const("size.effect_texture") if max_size is None else max_size
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    return _encode_png(image), image.width, image.height


def closed_around(png: bytes) -> bytes:
    """The picture without a step where its right border meets its left one: what lies beyond the right edge of the narrower picture runs out over its left."""
    with Image.open(io.BytesIO(png)) as image:
        mode = image.mode
        pixels = np.asarray(image.convert("RGBa") if mode == "RGBA" else image, float)
    over = pixels.shape[1] // 8
    if over == 0:
        return png
    share = np.linspace(0, 1, over)[None, :, None]
    left = pixels[:, -over:] * (1 - share) + pixels[:, :over] * share
    joined = np.concatenate([left, pixels[:, over:-over]], 1).round().astype("u1")
    return _encode_png(Image.fromarray(joined, "RGBa" if mode == "RGBA" else "LA").convert(mode))


def archive_texture_png(store: Store, png_bytes: bytes, *, source: str, prompt: str, rgba: bool = False) -> dict:
    """Keep the picture under its own hash. The answer is an entry of `textures` in a design, plus what the caller shows."""
    with read_texture_image(png_bytes, formats=("PNG",)) as image:
        width, height = image.size
    texture_id = hashlib.sha256(png_bytes).hexdigest()[:16]
    path = texture_directory(store) / f"{texture_id}.png"
    about = {"textureId": texture_id, "prompt": prompt, "width": width, "height": height, "source": source}
    if rgba:
        about["rgba"] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    archive_once(path, png_bytes)
    archive_once(path.with_suffix(".json"), json.dumps(about, ensure_ascii=False).encode("utf-8"))
    return {**about, "path": str(path), "url": data_url(png_bytes)}


def data_url(png_bytes: bytes) -> str:
    return PNG_DATA_URL + base64.b64encode(png_bytes).decode("ascii")


def entry(texture: dict) -> dict:
    """The part of an archived texture a design keeps."""
    result = {key: texture[key] for key in ENTRY_FIELDS}
    if "rgba" in texture:
        result["rgba"] = texture["rgba"]
    return result


def import_vfx_texture(store: Store, *, image_path: str | None = None, image_base64: str | None = None,
                       prompt: str, source: str = "import", rgba: bool = False) -> dict:
    """`prompt` says what the picture shows; the model that designs reads it, since it never sees the bytes."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise Problem(422, tr("请写一句话说明贴图画的是什么"), code="VFX_TEXTURE")
    if (image_path is None) == (image_base64 is None):
        raise Problem(422, tr("请提供 imagePath 或 imageBase64 其中之一"))
    if image_path is not None:
        path = Path(image_path)
        if not path.is_file():
            raise Problem(422, tr("找不到图片文件：{path}", path=image_path))
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise Problem(422, tr("读不出图片文件：{path}（{reason}）", path=image_path, reason=exc)) from exc
    else:
        raw = decode_image_base64(image_base64)
    # A user can switch the sampling rule later without resupplying the source.
    if type(rgba) is not bool:
        raise Problem(422, tr("rgba 需要布尔值"), code="VFX_TEXTURE")
    png, _, _ = process_texture_bytes(raw, rgba=True)
    return archive_texture_png(store, png, source=source, prompt=prompt.strip(), rgba=rgba)


PLACE = ("a place cut out of a reference, which shows this very pattern. Draw what the brief names in it: alone, complete and seen from the front, "
         "with its uneven strength, its gaps and its breaks. Go on with it where something covers it and where the picture ends in black")
GIVEN = "what the person gave as a reference. Follow it where it shows what the brief names, and draw nothing else of it"
DRAWN = "the whole effect {at:g} s after it begins, drawn before it was made. Follow it where it shows what the brief names, and draw nothing else of it"
MOMENTS = "moments of a video the person gave as a reference, in their order, each below its second. Follow them where they show what the brief names, and draw nothing else of them"
SO_FAR = "the drawing of this pattern so far, which is not accepted. The brief says what is wanted now"


# What a pattern is laid on, and what becomes of its picture there. Facts only: what is drawn, how many, where and how large is for the brief.
CARD = "card"
LAID = {
    CARD: "It is shown as it is, as a square. What reaches a border of the picture is cut off there in a straight line.",
    "streak": "It is shown on something that flies towards the upper border of the picture. What reaches a border is cut off there in a straight line.",
    "ribbon": ("It is the surface of a long band, unrolled: the band begins at the left border and ends at the right one, and the upper and the lower border are its "
               "two long sides. The band is bent and drawn out in length afterwards, so a bend that the brief speaks of is the band's and not in the picture. "
               "The upper and lower borders are the physical edges of the band."),
    "solid": ("It is the skin of a body, unrolled: it goes around the body once, so that the left and the right border meet, with the lower border at its foot. "
              "The upper border is at its other end."),
    "body": "It is laid over the whole surface of a model, from every side.",
}


def texture_prompt(prompt: str, grid: list[int], on: Sequence[str], shown: Sequence[str] = (), *, rgba: bool = False) -> str:
    """The sampling rule of the material. `on`: what it is laid on, names of LAID.
    `shown`: what the pictures are that go with it, one after another."""
    layout = " ".join(LAID[one] for one in on) if len(on) == 1 else "It is used in several ways. " + " ".join(f"{i}. {LAID[one]}" for i, one in enumerate(on, 1))
    if grid != [1, 1]:
        layout = (f"A flipbook of {grid[0]} columns and {grid[1]} rows with equal square cells and no lines between them. "
                  f"The cells show one motion from first to last, read left to right and top to bottom. Every cell is a picture of its own: {layout}")
    use = ("One square colour PNG. RGB supplies the surface colour, including black. Alpha supplies its opacity. "
           "Anything outside the described pattern is transparent." if rgba else
           "One square greyscale picture that is read as a pattern: white shows fully, grey partly, and pure black not at all. "
           "So it holds only what the brief names, and everything else is pure black.")
    return (f"{use} {layout} " + json.dumps({"brief": prompt}, ensure_ascii=False)
            + "".join(f"\nPicture {number} is {what}." for number, what in enumerate(shown, 1)))


def nobody_draws(ctx: Any, count: int) -> Problem | None:
    """Why `count` textures cannot be drawn now, None when there is somebody to ask. Nothing takes the place of a picture: the work stops
    and goes on once there is somebody."""
    why = ai.who(ctx).missing.get("draws")
    return why and Problem(why.status, tr("方案里有 {n} 张贴图要由图像模型来画，现在画不了：{reason}", n=count, reason=str(why)), code=why.code)


def _on_black(source: Path, target: Path) -> Path:
    """A pattern as the effect shows it: what is transparent in it is dark."""
    with Image.open(source) as image:
        pattern = image.convert("RGBA")
    Image.alpha_composite(Image.new("RGBA", pattern.size, (0, 0, 0, 255)), pattern).convert("L").save(target, "PNG")
    return target


def draw(ctx: Any, prompt: str, grid: list[int], on: Sequence[str], *, task: str, place: Path | None = None, references: Sequence[dict[str, Any]] = (),
         so_far: Path | None = None, rgba: bool = False) -> dict:
    """The pattern `prompt` from whoever draws, in the archive. A step of a run gets the finished picture `task` again. `warning`: it came
    out smaller than asked for, and the pattern is smaller for that reason.

    Whoever draws has in view what there is of these, and is told which is which: `place`, the pattern itself, cut out of a reference;
    `references`, the pictures and moments of the person as `references.workshop_pictures` gives them, or what was drawn of the whole effect
    before it was designed, each picture by itself; `so_far`, the drawing that this one is to replace. A channel that takes no pictures refuses them, and nothing is drawn without them."""
    pictures = designing.references(references)
    given, folder, drawn_at = designing.shown(pictures), ctx.new_dir(), {picture.label: row["at"] for picture, row in zip(pictures, references) if "at" in row}
    for name, data in given.files.items():
        (folder / name).write_bytes(data)
    last = so_far if so_far is None or rgba else _on_black(so_far, folder / "so_far.png")
    shown = [*([] if place is None else [(place, PLACE)]), *((folder / name, MOMENTS if isinstance(label, list) else DRAWN.format(at=drawn_at[label]) if label in drawn_at else GIVEN)
                                                                          for name, label in given.labels.items()),
             *([] if last is None else [(last, SO_FAR)])]
    drawn = ai.draw(ctx, texture_prompt(prompt, grid, on, [what for _, what in shown], rgba=rgba), task=task,
                    references=[path for path, _ in shown], check=lambda raw: process_texture_bytes(raw, rgba=rgba))
    png, width, height = drawn.checked
    if "solid" in on and grid == [1, 1]:
        png = closed_around(png)
    texture = archive_texture_png(ctx.store, png, source=drawn.by.id, prompt=prompt, rgba=rgba)
    if drawn.warning and max(width, height) < const("size.effect_texture"):
        texture["warning"] = drawn.warning
    return texture


def generate_vfx_texture(store: Store, *, prompt: str, grid: Sequence[int] = (1, 1), on: Sequence[str] = (CARD,), attachments: Any = None,
                         so_far: bytes | None = None, rgba: bool = False) -> dict:
    """A texture that a person or an agent orders by itself. Each order is a new picture. `attachments`: uploaded pictures and videos that
    show what is wanted; `so_far`: the picture that the new one is to replace."""
    if isinstance(on, str) or not on or not set(on) <= set(LAID):
        raise Problem(422, tr("贴图铺在什么上面要从 {allowed} 里选一种或几种，现在是 {value}", allowed="、".join(LAID), value=str(on)), code="VFX_TEXTURE")
    from .input_checks import InputError, validate_prompt

    try:
        prompt = validate_prompt(prompt)
    except InputError as exc:
        raise Problem(422, exc.user_message) from exc
    ctx, references, last = ai.here(store), workshop_pictures(store, attachments), None
    if so_far is not None:
        last = ctx.new_dir() / "given.png"
        last.write_bytes(process_texture_bytes(so_far, rgba=rgba)[0])
    return draw(ctx, prompt, list(grid), list(on), task=f"vfx-texture:{uuid4().hex}", references=references, so_far=last, rgba=rgba)


_RENDER = blender.PLAY + """
import bpy, json, shutil, sys
from pathlib import Path

job = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
exec(compile(job["script"], "<effect>", "exec"), {"__name__": "__main__", "bpy": bpy})
scene = bpy.context.scene
if scene.camera is None:
    raise ValueError("Set bpy.context.scene.camera to the camera that sees the texture")
for frame in play(scene, job["frames"]):
    first, *again = [i for i, asked in enumerate(job["frames"]) if asked == frame]
    render = scene.render
    render.resolution_x = render.resolution_y = job["size"]
    render.resolution_percentage = 100
    render.image_settings.file_format = 'PNG'
    render.image_settings.color_mode = 'RGBA'
    render.image_settings.color_depth = '8'
    render.use_file_extension = True
    render.filepath = str(Path(job["folder"]) / f"{first}.png")
    if "FINISHED" not in bpy.ops.render.render(write_still=True, scene=scene.name):
        raise ValueError(f"Blender did not render frame {frame}")
    for i in again:
        shutil.copyfile(render.filepath, Path(job["folder"]) / f"{i}.png")
"""


def blender_texture(store: Store, *, prompt: str, script: str, grid: list[int], frames: list[int], rgba: bool = False) -> dict:
    """One checked Blender scene for the whole strip. The host controls output paths, encoding and timing."""
    from .script_check import check_blender_script
    from .vfx import schema
    from .workflow import procs

    if not isinstance(prompt, str) or not prompt.strip():
        raise Problem(422, tr("请写一句话说明贴图画的是什么"), code="VFX_TEXTURE")
    if not isinstance(script, str) or not script.strip():
        raise Problem(422, tr("需要 Blender 脚本"), code="VFX_TEXTURE")
    check_blender_script(script)
    if type(rgba) is not bool:
        raise Problem(422, tr("rgba 需要布尔值"), code="VFX_TEXTURE")
    if not isinstance(grid, list) or len(grid) != 2 or any(type(n) is not int or n <= 0 for n in grid):
        raise Problem(422, tr("grid 需要两个正整数，分别是列数和行数"), code="VFX_TEXTURE")
    cols, rows = grid
    side = const("size.effect_texture") // max(grid)
    if side < 2:
        raise Problem(422, schema.grid_limit(), code="VFX_TEXTURE")
    if not isinstance(frames, list) or len(frames) != cols * rows or any(type(f) is not int for f in frames):
        raise Problem(422, tr("frames 需要按播放顺序填写 {n} 个 Blender 帧号", n=cols * rows), code="VFX_TEXTURE")
    with tempfile.TemporaryDirectory(prefix="as-mask-", ignore_cleanup_errors=True) as folder:
        dest = Path(folder)
        paths = [dest / f"{i}.png" for i in range(len(frames))]
        # Blender's render size starts at 4 pixels. Smaller final cells are filtered independently.
        size = max(4, side)
        blender.run_source(_RENDER, dict(script=script, frames=frames, size=size, folder=folder),
                           store=store, cwd=dest, writes=paths, what=tr("用 Blender 烘焙特效贴图"), limit="wait.blender_bake")
        sheet = Image.new("RGBA", (cols * side, rows * side))
        for i, path in enumerate(paths):
            procs.check_stop()
            with read_texture_image(path.read_bytes(), formats=("PNG",)) as image:
                if image.size != (size, size):
                    raise Problem(422, tr("第 {n} 帧的渲染尺寸与序列图不符，请检查相机和裁切设置", n=frames[i]), code="VFX_TEXTURE")
                cell = image.convert(sheet.mode).resize((side, side), Image.Resampling.LANCZOS)
                sheet.paste(cell, (i % cols * side, i // cols * side))
    return archive_texture_png(store, _encode_png(sheet), source="blender", prompt=prompt, rgba=rgba)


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


def _surface(layer: dict) -> str:
    """What a pattern of this layer is laid on, one of LAID."""
    kind = layer["kind"]
    if kind == "particles":
        return {"sprite": CARD}.get(layer["draw"]["type"], layer["draw"]["type"])
    if kind == "mesh":
        return "body" if layer["shape"]["type"] == "body" else "solid"
    return {"ribbon": "ribbon", "surface": CARD}[kind]


def asked_of(layers: Sequence[dict], name: str) -> tuple[list[int], list[str]]:
    """What the layers that draw a texture ask of its picture: the layout of its frames and all it is laid on."""
    from .vfx.schema import texture_inputs

    users = [(tuple(ref["grid"]) if ref["type"] == "image" else (1, 1), layer)
             for layer in layers for ref in texture_inputs((layer.get("look") or {}).get("mask"))
             if ref["texture"] == name]
    grids = {grid for grid, _ in users}
    if len(grids) != 1:
        raise Problem(422, tr("贴图 {name} 需要恰好一种帧格布局，现在是 {grids}", name=name, grids=sorted(grids)), code="VFX_TEXTURE")
    on = {_surface(layer) for _, layer in users}
    return list(grids.pop()), [one for one in LAID if one in on]
