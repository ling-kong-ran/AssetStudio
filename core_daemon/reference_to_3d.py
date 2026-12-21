"""Helpers for `model_3d(action="reference_to_3d")`: aligning a generated base model (a Tripo / Meshy
GLB) to a 2x2 four-view sheet and scoring it on the views it was not generated from.

    world X = width (front view, image right), Y = length (side view, image right),
    Z = height (up); the object is centred in X/Y and stands on Z = 0.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from .blueprint_vision import _split_4view_quadrants


def canonical_reference(ref_image_path: str | Path, out_path: str | Path, flip: tuple[bool, bool],
                        quadrants: dict[str, list[int]] | None = None) -> str:
    """Write a copy of the sheet whose top panel is mirrored so every view follows the product
    camera conventions (only needed when the drawing mirrors the top view against side/front)."""
    with Image.open(Path(ref_image_path).expanduser()) as im:
        im.load()
        sheet = im.convert("RGB")
    flip_l, flip_w = flip
    if not (flip_l or flip_w):
        return str(ref_image_path)
    quads = _split_4view_quadrants(sheet, quadrants=quadrants)
    w, h = sheet.size
    # Recompose with the same split the loader uses: top panel is the top-right region
    from .blueprint_vision import _sheet_split_lines

    rs, ct, _cb = _sheet_split_lines(sheet) if not quadrants else (h // 2, w // 2, w // 2)
    top = quads["top"]
    if flip_l:
        top = top.transpose(Image.FLIP_LEFT_RIGHT)
    if flip_w:
        top = top.transpose(Image.FLIP_TOP_BOTTOM)
    out = sheet.copy()
    box = tuple(int(v) for v in quadrants["top"]) if quadrants and "top" in quadrants else (ct, 0, w, rs)
    out.paste(top, box[:2])
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_p)
    return str(out_p)


def summarize_stage(fid: dict[str, Any] | None) -> dict[str, Any]:
    if not fid:
        return {}
    return {k: fid.get(k) for k in ("geometryScore", "appearanceScore", "structureScore", "overallScore", "constructionScore",
                                    "heldOutViews", "orthoGeometryScore", "geometryCeiling", "sheetPath") if k in fid}
