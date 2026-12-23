"""Produce a reviewable front / right / top draft from one concept image.

An image model redraws the concept as orthographic views. Without one there is no draft.
"""
from __future__ import annotations

from pathlib import Path
import shutil

from PIL import Image, ImageOps

from .fidelity import load_view
from .i18n import tr
from .local_reconstruction import local_file, measure_parts
from .store import Problem


def make_sheet(source_path, views, output_path):
    """2x2 sheet with the reference in the first slot, never an independent test view."""
    sheet = Image.new("RGB", (1280, 1280), "white")
    for i, src in enumerate((source_path, views["top"], views["front"], views["right"])):
        with Image.open(src) as im:
            tile = ImageOps.contain(im.convert("RGBA"), (608, 608), method=Image.Resampling.LANCZOS)
        if i == 1:  # standard +X right, +Z down to the studio's Y-horizontal convention
            tile = tile.transpose(Image.Transpose.ROTATE_270)
        sheet.paste(tile, ((i % 2)*640 + (640-tile.width)//2, (i//2)*640 + (640-tile.height)//2), tile)
    sheet.save(output_path)


def _turnaround_views(store, src, job_dir, asked, record):
    """Views an image model drew from the concept: their files, the channel, whether they agree with each other and what
    was wrong with the picture."""
    from . import turnaround, turnaround_draw

    work = job_dir / "turnaround"
    work.mkdir(exist_ok=True)
    sheet = work / "sheet.png"
    channel = turnaround_draw.require(store)["name"]
    warning = None
    if not sheet.is_file():  # one that was drawn before a later step failed is not drawn again
        warning = turnaround_draw.draw(store, src, turnaround.prompt(turnaround.key_colour(src)), sheet, asked, record)
    try:
        result = turnaround.ingest(work, sheet=sheet)
    except (Problem, ValueError, IndexError) as exc:
        sheet.unlink()
        raise Problem(422, tr("图像模型画出的四视图无法切分（{exc}）", exc=exc)) from exc
    # The registered side view is the right side with the object's front at the left, and the top view
    # has the front at the bottom. That is already the orientation make_sheet and the reconstruction expect.
    paths = {}
    for key, view in (("front", "front"), ("right", "side"), ("top", "top")):
        dest = job_dir / f"draft_{key}.png"
        shutil.copyfile(result["views"][view]["path"], dest)
        paths[key] = str(dest)
    return paths, channel, result["consistency"]["consistent"], warning


def prepare_concept(store, source_path: Path, job_dir: Path, *, record, asked=None, target_length=None) -> dict:
    """`asked` and `record` keep the request for the drawings, see turnaround_draw.draw."""
    src = local_file(source_path, image=True)
    job_dir = job_dir.resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    paths, channel, consistent, smaller = _turnaround_views(store, src, job_dir, asked, record)
    warnings = [tr("正视、右视和俯视图由图像模型（{provider}）根据概念图重新绘制。背面和被遮挡的结构是模型的推断，不是观测结果，请逐张核对。", provider=channel)]
    if smaller:
        warnings.append(smaller)
    if not consistent:
        warnings.append(tr("这几张图之间的比例不一致，建议修改视图或重新生成。"))
    sheet = job_dir / "draft_sheet.png"
    make_sheet(src, paths, sheet)
    inputs = {k: load_view(paths[k], is_ref=True) for k in ("front", "right", "top")}
    regions = measure_parts(inputs, target_length=target_length or 1.0)
    return {"views": paths, "sheetPath": str(sheet), "draftGlbPath": None, "warnings": warnings, "parts": regions["parts"]}
