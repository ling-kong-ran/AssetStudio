"""Produce a reviewable front / right / top draft from one concept image.

An image model redraws the concept as orthographic views when one is reachable.
Without one, the views are a geometric guess from the concept's own silhouette.
"""
from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt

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


def _silhouette_draft(src, out_dir):
    """Low-resource geometric hypothesis. Infer local thickness from foreground medial radii."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        im.thumbnail((480, 480), Image.Resampling.LANCZOS)
        rgb, mask = load_view(im, is_ref=True)
    if mask.sum() < 32 or mask.all():
        raise Problem(422, tr("无法分离物体，请使用透明或纯色背景的概念图"))
    yy, xx = np.nonzero(mask)
    box = np.s_[yy.min():yy.max()+1, xx.min():xx.max()+1]
    rgb, mask = rgb[box], mask[box]
    # A circle through the width of each foreground run gives a smoothly rounded
    # depth profile. Vertical distance prevents long horizontal bars becoming discs.
    y, x = np.indices(mask.shape)
    def radii(coord, axis):
        low = np.maximum.accumulate(np.where(mask, -1, coord), axis=axis)
        end = np.where(mask, mask.shape[axis], coord)
        high = np.flip(np.minimum.accumulate(np.flip(end, axis=axis), axis=axis), axis=axis)
        return np.sqrt(np.maximum(0, (coord-low-.5)*(high-coord-.5))) * mask
    half = np.minimum(radii(x, 1), np.maximum(radii(y, 0), distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]))
    depth = max(2, int(np.ceil(half.max())))
    d = np.abs(np.arange(-depth, depth)+.5)
    # Keep the colour of the nearest visible pixel in each inferred column.
    side = np.zeros((mask.shape[0], len(d), 4), np.uint8)
    top = np.zeros((len(d), mask.shape[1], 4), np.uint8)
    for j, offset in enumerate(d[:depth]):
        hit = mask & (half >= offset)
        rows = np.flatnonzero(hit.any(axis=1))
        cols = np.flatnonzero(hit.any(axis=0))
        side[rows, j, :3] = rgb[rows, mask.shape[1]-1-hit[rows, ::-1].argmax(axis=1)]
        top[j, cols, :3] = rgb[hit[:, cols].argmax(axis=0), cols]
        side[rows, j, 3] = top[j, cols, 3] = 255
    side[:, depth:] = side[:, :depth][:, ::-1]
    top[depth:] = top[:depth][::-1]
    paths = {}
    for key, pixels in (("front", np.dstack([rgb, mask.astype(np.uint8)*255])), ("right", side), ("top", top)):
        dest = out_dir / f"draft_{key}.png"
        ImageOps.expand(Image.fromarray(pixels), border=18).save(dest)
        paths[key] = str(dest)
    return paths


def _turnaround_views(store, src, job_dir):
    """Views an image model drew from the concept. Problem with a user-facing reason when it cannot."""
    from . import turnaround, turnaround_draw

    work = job_dir / "turnaround"
    work.mkdir(exist_ok=True)
    sheet = work / "sheet.png"
    try:
        drawn = turnaround_draw.draw(store, src, turnaround.prompt(turnaround.key_colour(src)), sheet)
    except Problem as exc:
        if not turnaround_draw.available(store):
            raise Problem(422, tr("没有可用的图像模型。请在「AI 渠道」配置图像模型，或让 Agent 用自己的出图工具画好四视图后提供。")) from exc
        raise Problem(422, tr("图像模型没有画出可用的四视图。请检查「AI 渠道」里的图像模型设置后重试，或让 Agent 用自己的出图工具画好四视图后提供。")) from exc
    try:
        result = turnaround.ingest(work, sheet=sheet)
    except (Problem, ValueError, IndexError) as exc:
        raise Problem(422, tr("图像模型画出的四视图无法切分（{exc}）", exc=exc)) from exc
    # The registered side view is the right side with the object's front at the left, and the top view
    # has the front at the bottom. That is already the orientation make_sheet and the reconstruction expect.
    paths = {}
    for key, view in (("front", "front"), ("right", "side"), ("top", "top")):
        dest = job_dir / f"draft_{key}.png"
        shutil.copyfile(result["views"][view]["path"], dest)
        paths[key] = str(dest)
    return paths, drawn, result["consistency"]["consistent"]


def prepare_concept(store, source_path: Path, job_dir: Path, *, target_length=None) -> dict:
    src = local_file(source_path, image=True)
    job_dir = job_dir.resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        paths, drawn, consistent = _turnaround_views(store, src, job_dir)
    except Problem as exc:
        paths = _silhouette_draft(src, job_dir)
        method = "silhouette"
        warnings = [tr("没有画出四视图：{exc}。已把原图当作正视图，根据轮廓估计厚度。侧视和俯视仅供检查体积。", exc=exc)]
    else:
        method = "turnaround"
        warnings = [tr("正视、右视和俯视图由图像模型（{provider}）根据概念图重新绘制。背面和被遮挡的结构是模型的推断，不是观测结果，请逐张核对。", provider=drawn["provider"])]
        if drawn["warning"]:
            warnings.append(drawn["warning"])
        if not consistent:
            warnings.append(tr("这几张图之间的比例不一致，建议修改视图或重新生成。"))
    sheet = job_dir / "draft_sheet.png"
    make_sheet(src, paths, sheet)
    inputs = {k: load_view(paths[k], is_ref=True) for k in ("front", "right", "top")}
    regions = measure_parts(inputs, target_length=target_length or 1.0)
    return {"views": paths, "sheetPath": str(sheet), "draftGlbPath": None,
            "warnings": warnings, "parts": regions["parts"], "method": method}
