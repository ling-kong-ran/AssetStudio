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


def nobody():
    """What a person reads when nobody can draw the views of a concept job."""
    return tr("没有可用的生图渠道，无法把概念图画成正视、右视和俯视图。请在「AI 渠道」配置生图渠道，然后重试。")


def unanswered(reason):
    """What a person reads when the drawing request got no answer. Nobody retries these jobs in the app."""
    return tr("画正视、右视和俯视图的请求没有收到结果：{reason}。图可能已经画出并计费，这个任务不会再画一次。新建任务会重新画，并再次计费。", reason=reason)


def sheet_of(job_dir):
    """The picture the image model draws all views on."""
    return job_dir / "turnaround" / "sheet.png"


def _turnaround_views(store, src, job_dir, job, save):
    """Views an image model drew from the concept: their files and whether they agree with each other."""
    from . import projects, turnaround, turnaround_draw

    sheet = sheet_of(job_dir)
    work = sheet.parent
    work.mkdir(exist_ok=True)
    if not sheet.is_file():  # one that was drawn before a later step failed is not drawn again
        job["drawnBy"] = turnaround_draw.require(store, nobody)["name"]

        def record(asked, _drawn):
            job["asked"] = asked
            save()

        job["drawingWarning"] = turnaround_draw.draw(
            store, src, turnaround.prompt(turnaround.key_colour(src)), sheet, job.get("asked"), record,
            project=projects.owner(store, "reference_job", job["id"]), unanswered=unanswered)
        save()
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
    return paths, result["consistency"]["consistent"]


def prepare_concept(store, source_path: Path, job_dir: Path, job: dict, save, *, target_length=None) -> dict:
    """`job` keeps the request for the drawings and who made them, `save` writes it down."""
    src = local_file(source_path, image=True)
    job_dir = job_dir.resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    paths, consistent = _turnaround_views(store, src, job_dir, job, save)
    warnings = [tr("正视、右视和俯视图由图像模型（{provider}）根据概念图重新绘制。背面和被遮挡的结构是模型的推断，不是观测结果，请逐张核对。", provider=job["drawnBy"])]
    if job.get("drawingWarning"):
        warnings.append(job["drawingWarning"])
    if not consistent:
        warnings.append(tr("这几张图之间的比例不一致，建议修改视图或重新生成。"))
    sheet = job_dir / "draft_sheet.png"
    make_sheet(src, paths, sheet)
    inputs = {k: load_view(paths[k], is_ref=True) for k in ("front", "right", "top")}
    regions = measure_parts(inputs, target_length=target_length or 1.0)
    return {"views": paths, "sheetPath": str(sheet), "warnings": warnings, "parts": regions["parts"]}
