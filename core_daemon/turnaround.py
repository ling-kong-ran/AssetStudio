"""Orthographic turnaround sheets: key colour, prompt, split, register and rulers.

A single concept fixes one camera. An image model can redraw the same design as
front, right side, back and top orthographic views. Those views are hypotheses,
but measurable ones: every part can be read off a ruler instead of guessed
through perspective, and each view later becomes a projection texture.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .store import Problem
from .turnaround_agree import FLOOR, explained, grids, largest_box

VIEWS = ("front", "side", "back", "top")
# Sheet cell of each view, (row, column) in the 2x2 layout the prompt asks for.
CELLS = {"front": (0, 0), "side": (0, 1), "back": (1, 0), "top": (1, 1)}
# World axes of the image u (right) and v (up) directions. Blender frame:
# X right, Y rear, Z up, front camera on -Y.
AXES = {"front": ("x", "z"), "side": ("y", "z"), "back": ("-x", "z"), "top": ("x", "y")}
KEYS = {
    "white": (255, 255, 255),
    "grey": (128, 128, 128),
    "blue": (70, 150, 255),
    "green": (40, 190, 90),
    "magenta": (255, 0, 255),
}
SPREAD_LIMIT = 8.0
# Below this share of common colour the sheet probably shows something else.
PALETTE_FLOOR = 0.45
# Points the least explained drawing must gain before the side view is mirrored.
# Sheets whose views agree move under 1 either way.
FACING_GAIN = 4.0


def _border(rgb):
    h, w = rgb.shape[:2]
    t = max(2, min(h, w) // 64)
    edge = np.concatenate([rgb[:t].reshape(-1, 3), rgb[-t:].reshape(-1, 3),
                           rgb[:, :t].reshape(-1, 3), rgb[:, -t:].reshape(-1, 3)])
    return np.median(edge, axis=0)


def key_colour(concept_path):
    """Pick the sheet background that is farthest from the subject's colours."""
    with Image.open(concept_path) as image:
        rgba = np.asarray(image.convert("RGBA").resize((256, 256)), dtype=np.float32)
    rgb = rgba[:, :, :3]
    subject = rgba[:, :, 3] > 127
    if subject.all():
        subject = np.abs(rgb - _border(rgb)).max(axis=2) > 28
    pixels = rgb[subject]
    if len(pixels) < 64:
        return "white"
    scores = {}
    for name, colour in KEYS.items():
        distance = np.abs(pixels - np.asarray(colour, np.float32)).max(axis=1)
        # A few percent of the subject may match, more would punch holes.
        scores[name] = float(np.percentile(distance, 3))
    # Image models draw clean white sheets most reliably. Keep it when it is safe.
    if scores["white"] >= 40:
        return "white"
    return max(scores, key=scores.get)


def prompt(key="white", notes=""):
    r, g, b = KEYS[key]
    background = "pure white" if key == "white" else f"flat {key} (#{r:02x}{g:02x}{b:02x})"
    extra = f" Design notes from the modeller: {notes.strip()}" if notes.strip() else ""
    return (
        "Using the attached concept image as the exact design reference, draw an orthographic "
        "turnaround model sheet of this same object for a 3D modeller. Lay out FOUR views in a "
        "2x2 grid of equal cells with clear empty margins between them: top-left = FRONT view, "
        "top-right = RIGHT SIDE view with the front of the object pointing to the LEFT, "
        "bottom-left = BACK view, bottom-right = TOP view looking straight down with the front "
        "of the object pointing to the BOTTOM of the cell. Strict orthographic projection: no "
        "perspective, no three-quarter angle. Same scale in all four cells; front, side and back "
        "share one ground level and one height. Keep every part, proportion, colour and material "
        "of the reference. Infer hidden sides plausibly and keep them consistent between views. "
        "Flat even lighting, no cast shadows, no ground shadow, no ground line. The whole background, including "
        f"every see-through gap inside the object, is one {background} colour that appears "
        "nowhere on the object. No text, labels, arrows, borders, dividing lines or grid lines." + extra
    )


def _foreground(rgba):
    rgb = rgba[:, :, :3].astype(np.float32)
    if rgba[:, :, 3].min() < 128:
        mask = rgba[:, :, 3] > 127
    else:
        mask = np.abs(rgb - _border(rgb)).max(axis=2) > 26
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    floor = max(12, mask.size * 2e-5)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= floor
    # The outermost pixel ring is a blend with the background colour.
    return cv2.erode(keep[labels].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def _clean_edges(rgb, mask):
    """Replace the antialiased rim, which is tinted by the background, with the
    nearest interior colour. Thin runs without an interior keep their pixels."""
    interior = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if not interior.any():
        return rgb
    distance, labels = cv2.distanceTransformWithLabels((~interior).astype(np.uint8), cv2.DIST_L2, 5,
                                                       labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros((labels.max() + 1, 3), np.uint8)
    lookup[labels[interior]] = rgb[interior]
    rim = mask & ~interior & (distance <= 4)
    out = rgb.copy()
    out[rim] = lookup[labels[rim]]
    return out


def _gap(profile, low, high):
    """Centre of the widest empty band inside [low, high)."""
    empty = profile[low:high] <= max(1, profile.max() * 0.002)
    best, start = (0, (low + high) // 2), None
    for i, flag in enumerate(np.append(empty, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start > best[0]:
                best = (i - start, low + (start + i) // 2)
            start = None
    return best


def _max_contiguous_run(line):
    """Longest consecutive True run in a 1D boolean array."""
    if not line.any():
        return 0
    padded = np.concatenate(([False], line, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    return int((ends - starts).max()) if len(starts) else 0


def _without_rules(mask):
    """Drop thin frame and divider lines that run continuously across the sheet.

    Wide side-by-side drawings can exceed 85% combined row coverage while still
    having a clean white margin between the two cells; only thin continuous
    strokes (or nearly solid full-span rules) are removed.
    """
    out = mask.copy()
    for axis in (0, 1):
        # axis=0 scans columns (length=h); axis=1 scans rows (length=w).
        length = mask.shape[0] if axis == 0 else mask.shape[1]
        span = mask.shape[1] if axis == 0 else mask.shape[0]
        max_thickness = max(10, int(span * 0.02))
        means = mask.mean(axis=axis)
        cand = np.zeros(span, dtype=bool)
        for i in np.nonzero(means >= 0.85)[0]:
            line = mask[:, i] if axis == 0 else mask[i, :]
            if means[i] >= 0.96 or _max_contiguous_run(line) >= int(length * 0.85):
                cand[i] = True
        # Only drop thin bands (frame/divider strokes), never thick object silhouettes.
        keep_drop = np.zeros(span, dtype=np.uint8)
        padded = np.concatenate(([False], cand, [False]))
        diff = np.diff(padded.astype(np.int8))
        for s, e in zip(np.nonzero(diff == 1)[0], np.nonzero(diff == -1)[0]):
            if e - s <= max_thickness:
                keep_drop[s:e] = 1
        full = cv2.dilate(keep_drop[None, :], np.ones((1, 7), np.uint8))[0].astype(bool)
        if axis == 0:
            out[:, full] = False
        else:
            out[full, :] = False
    return out


def _without_ground_line(cell):
    """Drop ground lines and leftover frame strokes: thin bands at the very
    bottom that run wider than everything drawn above them."""
    rows = np.nonzero(cell.any(axis=1))[0]
    if len(rows) < 12:
        return cell
    width = cell.shape[1]
    left = np.where(cell.any(axis=1), np.argmax(cell, axis=1), width)
    right = np.where(cell.any(axis=1), width - np.argmax(cell[:, ::-1], axis=1), 0)
    margin = max(3, int(width * 0.02))
    limit = max(4, int(len(rows) * 0.02))
    drop, band = [], []
    for r in rows[::-1]:
        # Compare with rows clear of the band itself, whose own rows are just as wide.
        above = rows[rows < r - limit]
        if not len(above):
            break
        wider = left[r] < left[above].min() - margin and right[r] > right[above].max() + margin
        if wider and (not band or band[-1] - r == 1):
            band.append(r)
        elif wider:
            drop, band = drop + band, [r]
        else:
            break
        if len(band) > limit:
            # Too thick for a stroke: this is part of the object, keep everything from here up.
            band = []
            break
    drop += band
    if not drop:
        return cell
    out = cell.copy()
    out[drop] = False
    return out


def split(rgba):
    """Cut a 2x2 sheet into {view: (rgb, mask)} crops around each drawing."""
    mask = _without_rules(_foreground(rgba))
    h, w = mask.shape
    width_x, cut_x = _gap(mask.sum(axis=0), int(w * 0.3), int(w * 0.7))
    width_y, cut_y = _gap(mask.sum(axis=1), int(h * 0.3), int(h * 0.7))
    if not width_x or not width_y:
        raise Problem(422, "The sheet has no clear gap between its four views. Regenerate it with margins.")
    out = {}
    for view, (row, column) in CELLS.items():
        y0, y1 = (0, cut_y) if row == 0 else (cut_y, h)
        x0, x1 = (0, cut_x) if column == 0 else (cut_x, w)
        cell = mask[y0:y1, x0:x1] = _without_ground_line(mask[y0:y1, x0:x1])
        ys, xs = np.nonzero(cell)
        if len(xs) < 64:
            raise Problem(422, f"The {view} cell of the sheet is empty")
        box = (x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1)
        crop = mask[box[1]:box[3], box[0]:box[2]].copy()
        out[view] = (_clean_edges(rgba[box[1]:box[3], box[0]:box[2], :3], crop), crop)
    return out


def _single(path):
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA"))
    mask = _foreground(rgba)
    ys, xs = np.nonzero(mask)
    if len(xs) < 64:
        raise Problem(422, f"No drawing found in {Path(path).name}")
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    crop = mask[box[1]:box[3], box[0]:box[2]].copy()
    return _clean_edges(rgba[box[1]:box[3], box[0]:box[2], :3], crop), crop


def _support(mass, bulk):
    """Pixel range of a drawing along one axis, optionally ignoring thin runs."""
    floor = 0.25 * np.median(mass[mass > 0]) if bulk else 1
    keep = np.nonzero(mass >= floor)[0]
    return float(keep[0]), float(keep[-1] + 1)


def _line(lo_px, hi_px, lo, hi):
    """(world value at pixel 0, world units per pixel) of a linear map."""
    k = (hi - lo) / (hi_px - lo_px)
    return lo - lo_px * k, k


def _match(mass, reference, reference_line, bulk):
    """Fit one axis of a view to the same world axis of a registered view.

    Both mass arrays run in the direction of increasing world coordinate.
    """
    origin, k = reference_line
    a, b = _support(reference, bulk)
    return _line(*_support(mass, bulk), origin + a * k, origin + b * k)


def register(crops, size=1.0):
    """Common metric frame. Returns (dimensions, per-view extents, consistency).

    An extent is the world coordinate at the left, right, bottom and top edge
    of a crop, in that view's axes. Front is drawn isotropically and defines
    X and Z, side adds Y. Back and top are fitted to that frame per axis.

    Antennas, cables and other thin runs are often redrawn at a different angle
    in each view. Each fit can therefore use the full extent or only the bulk
    of the drawing. A correct fit keeps the back and top drawings isotropic, so
    the combination with the least aspect error wins, full extents on ties.
    """
    # Mass along u (columns, left to right) and along v (rows, bottom to top).
    u = {view: mask.sum(axis=0) for view, (_, mask) in crops.items()}
    v = {view: mask.sum(axis=1)[::-1] for view, (_, mask) in crops.items()}
    a, b = _support(u["front"], True)
    front_x = (-(a + b) / 2, 1.0)
    front_z = (0.0, 1.0)
    a, b = _support(u["side"], True)
    options = (False, True)
    top = None
    for side_bulk in options:
        side_z = _match(v["side"], v["front"], front_z, side_bulk)
        side_y = (-(a + b) / 2 * side_z[1], side_z[1])
        for x_bulk in options:
            for y_bulk in options:
                top_x = _match(u["top"], u["front"], front_x, x_bulk)
                top_y = _match(v["top"], u["side"], side_y, y_bulk)
                error = 100 * abs(top_x[1] / top_y[1] - 1) + 1.5 * (side_bulk + x_bulk + y_bulk)
                if top is None or error < top[0]:
                    top = (error, side_z, side_y, top_x, top_y, 100 * abs(top_x[1] / top_y[1] - 1))
    _, side_z, side_y, top_x, top_y, top_error = top
    back = None
    for x_bulk in options:
        for z_bulk in options:
            back_x = _match(u["back"][::-1], u["front"], front_x, x_bulk)
            back_z = _match(v["back"], v["front"], front_z, z_bulk)
            error = 100 * abs(back_x[1] / back_z[1] - 1) + 1.5 * (x_bulk + z_bulk)
            if back is None or error < back[0]:
                back = (error, back_x, back_z, 100 * abs(back_x[1] / back_z[1] - 1))
    _, back_x, back_z, back_error = back

    def edges(line, count, mirrored=False):
        ends = (line[0], line[0] + count * line[1])
        return ends[::-1] if mirrored else ends

    extents = {
        "front": (*edges(front_x, len(u["front"])), *edges(front_z, len(v["front"]))),
        "side": (*edges(side_y, len(u["side"])), *edges(side_z, len(v["side"]))),
        "back": (*edges(back_x, len(u["back"]), True), *edges(back_z, len(v["back"]))),
        "top": (*edges(top_x, len(u["top"])), *edges(top_y, len(v["top"]))),
    }
    lo = np.array([min(extents["front"][0], extents["top"][0]), extents["side"][0], 0.0])
    hi = np.array([max(extents["front"][1], extents["top"][1]), extents["side"][1],
                   max(extents["front"][3], extents["side"][3])])
    scale = size / float((hi - lo).max())
    extents = {view: tuple(float(x * scale) for x in extent) for view, extent in extents.items()}
    width, depth, height = ((hi - lo) * scale).tolist()
    consistent = max(back_error, top_error) <= SPREAD_LIMIT
    return (
        {"width": round(width, 4), "depth": round(depth, 4), "height": round(height, 4)},
        extents,
        {
            "backAspect": round(back_error, 1),
            "topAspect": round(top_error, 1),
            # Front and side define the frame. A redundant drawing that disagrees is not a target.
            "trusted": ["front", "side"] + [view for view, error in (("back", back_error), ("top", top_error))
                                            if error <= SPREAD_LIMIT],
            "consistent": consistent,
            "note": "Percent aspect disagreement of the back and top drawings with the front and side frame."
            + ("" if consistent else " High: inspect the rulers, regenerate the sheet, or trust front and side."),
        },
    )


def _outlines(crops, extents):
    return grids({view: mask for view, (_, mask) in crops.items()}, extents)


def _mirrored(crop):
    return tuple(np.ascontiguousarray(layer[:, ::-1]) for layer in crop)


def _flipped(crop):
    return tuple(np.ascontiguousarray(layer[::-1]) for layer in crop)


def swap_front_rear(crops):
    """The same drawings read with the object's front at the other end."""
    return {**crops, "side": _mirrored(crops["side"]), "top": _flipped(crops["top"])}


def facing(crops):
    """Crops with the side drawing mirrored when that makes it agree with the top, else None.

    Image models sometimes draw the side view facing the other way. Front, side and
    top then allow less of a solid than with the side mirrored. Only the pair
    can be tested: which of the two has the front at the wrong end shows in the
    concept, not in the outlines.
    """
    def lowest(candidate):
        drawn, _ = _outlines(candidate, register(candidate)[1])
        return min(explained(drawn, ("front", "side", "top"))[0].values())

    turned = {**crops, "side": _mirrored(crops["side"])}
    return turned if lowest(turned) - lowest(crops) >= FACING_GAIN else None


def agreement(crops, extents, candidates):
    """Which of the candidate back and top drawings can be modelling targets
    beside front and side. Returns (trusted, {view: percent}, conflicts).

    The percent of a trusted view is how much of it the trusted views together
    explain. For a view left out it is the least explained drawing with that
    view taken in. A conflict names that drawing, where nothing stands behind
    it, and the view left out over it. Front and side define the frame, so a
    conflict between those two leaves nothing out.
    """
    drawn, axes = _outlines(crops, extents)
    trusted, conflicts, rejected = ["front", "side"], [], {}
    percent, left_out = explained(drawn, trusted)
    for view in (None, "back", "top"):
        if view:
            share, left_out = explained(drawn, trusted + [view])
        else:
            share = percent
        weakest = min(share, key=share.get)
        if share[weakest] < FLOOR:
            conflicts.append({"view": weakest, "box": largest_box(left_out[weakest], weakest, axes),
                              "explainedPct": share[weakest], "leftOut": view})
        if not view:
            continue
        if share[weakest] >= FLOOR and view in candidates:
            trusted.append(view)
            percent = share
        else:
            rejected[view] = share[weakest]
    return trusted, {**percent, **rejected}, conflicts


def _step(span):
    raw = span / 8
    base = 10 ** np.floor(np.log10(raw))
    return float(min((m * base for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw)))


def _ruler(view, rgb, mask, extent, cell=760, pad=64):
    """Drawing on a metric grid. Tick labels are world coordinates in metres."""
    u0, u1, v0, v1 = extent
    h, w = mask.shape
    zoom = (cell - 2 * pad) / max(w, h)
    tw, th = max(1, round(w * zoom)), max(1, round(h * zoom))
    canvas = Image.new("RGB", (cell, cell), (246, 246, 248))
    art = Image.fromarray(np.dstack([rgb, mask.astype(np.uint8) * 255]), "RGBA").resize((tw, th), Image.LANCZOS)
    ox, oy = (cell - tw) // 2, (cell - th) // 2
    canvas.paste(art, (ox, oy), art)
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = ImageFont.load_default(size=13)
    bold = ImageFont.load_default(size=16)
    step = _step(max(abs(u1 - u0), v1 - v0))
    for k in range(int(np.ceil(min(u0, u1) / step)), int(np.floor(max(u0, u1) / step)) + 1):
        value = k * step
        x = ox + (value - u0) / (u1 - u0) * tw
        draw.line([(x, oy - 8), (x, oy + th + 8)], fill=(20, 60, 160, 70 if k else 150), width=1)
        draw.text((x, oy + th + 12), f"{value:.2f}".rstrip("0").rstrip(".") or "0", fill=(20, 40, 120), font=font, anchor="mt")
    for k in range(int(np.ceil(v0 / step)), int(np.floor(v1 / step)) + 1):
        value = k * step
        y = oy + th - (value - v0) / (v1 - v0) * th
        draw.line([(ox - 8, y), (ox + tw + 8, y)], fill=(20, 60, 160, 70 if k else 150), width=1)
        draw.text((ox - 12, y), f"{value:.2f}".rstrip("0").rstrip(".") or "0", fill=(20, 40, 120), font=font, anchor="rm")
    a, b = AXES[view]
    side = {"front": "FRONT", "side": "RIGHT SIDE (front of object at left)", "back": "BACK (X runs right to left)",
            "top": "TOP (front of object at bottom)"}[view]
    draw.text((10, 8), f"{side}   u = {a.upper().lstrip('-')}, v = {b.upper()}", fill=(10, 10, 10), font=bold)
    return canvas


def _palette(rgb, mask):
    bins = (rgb[mask] // 64).astype(np.int64)
    counts = np.bincount((bins[:, 0] * 4 + bins[:, 1]) * 4 + bins[:, 2], minlength=64).astype(np.float64)
    return counts / max(1.0, counts.sum())


def palette_agreement(concept_path, crops):
    """Share of colour mass the drawings and the concept have in common, 0..1.

    An image model sometimes returns a different object altogether. Shape
    cannot tell, the concept is a perspective view, but its colours should
    reappear in the drawings.
    """
    with Image.open(concept_path) as image:
        rgba = np.asarray(image.convert("RGBA").resize((384, 384)))
    subject = _palette(rgba[:, :, :3], _foreground(rgba))
    drawn = sum(_palette(rgb, mask) for rgb, mask in (crops[view] for view in ("front", "side"))) / 2
    return float(np.minimum(subject, drawn).sum())


def ingest(out_dir, *, sheet=None, images=None, crops=None, placeholders=(), size=1.0, concept=None):
    """Store registered views, masks and ruler sheet. Returns public metadata.

    The drawings come from one sheet, from separate images, or as crops that
    were registered before together with the names of their placeholder views.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if type(size) not in (int, float) or not 0.01 <= size <= 100:
        raise Problem(422, "size is the longest dimension in metres, 0.01..100")
    made_up = list(placeholders)
    if sheet is not None:
        with Image.open(sheet) as image:
            if min(image.size) < 512:
                raise Problem(422, "The turnaround sheet must be at least 512 px on its short side")
            crops = split(np.asarray(image.convert("RGBA")))
    elif crops is None:
        missing = [view for view in ("front", "side") if view not in (images or {})]
        if missing:
            raise Problem(422, "Provide sheet_path, or at least front and side images")
        crops = {view: _single(path) for view, path in images.items() if view in VIEWS}
        # A missing back or top falls back to what symmetry allows.
        if "back" not in crops:
            rgb, mask = crops["front"]
            crops["back"] = (rgb[:, ::-1].copy(), mask[:, ::-1].copy())
        if "top" not in crops:
            fw, sw = crops["front"][1].shape[1], crops["side"][1].shape[1]
            scale = crops["front"][1].shape[0] / crops["side"][1].shape[0]
            shape = (max(2, round(sw * scale)), fw)
            crops["top"] = (np.full((*shape, 3), 128, np.uint8), np.ones(shape, bool))
            # A placeholder rectangle keeps the frame complete. It is no outline to match.
            made_up.append("top")
    turned = None if "top" in made_up else facing(crops)
    crops = turned or crops
    dims, extents, consistency = register(crops, float(size))
    trusted, percent, conflicts = agreement(crops, extents, [view for view in consistency["trusted"] if view not in made_up])
    consistency.update(
        trusted=trusted, consistent=len(trusted) == len(VIEWS), agreement=percent, conflicts=conflicts,
        repairs=["side_mirrored"] if turned else [],
    )
    consistency["note"] = (
        "backAspect and topAspect: percent aspect disagreement with the front and side frame. agreement: percent of "
        "each drawing that the other trusted drawings leave room for. Only trusted views are modelling targets."
        + (" The side drawing faced the other way from the top drawing and was mirrored. Check on the rulers that the "
           "end the concept shows as the front is at the left of the side view and the bottom of the top view. If it "
           "is at the other end in both, call asset_views with params.swap_front_rear:true." if turned else "")
        + (" conflicts lists regions of a drawing that nothing stands behind once the leftOut view is taken in, as "
           "boxes in that drawing's metres." if conflicts else "")
        + (" Front and side contradict each other, so a model that matches one will miss the other: draw the sheet again."
           if any(row["leftOut"] is None for row in conflicts) else "")
    )
    if concept is not None:
        shared = palette_agreement(concept, crops)
        consistency["conceptPalette"] = round(shared, 2)
        if shared < PALETTE_FLOOR:
            consistency["consistent"] = False
            consistency["note"] += (" The drawings share few colours with the concept: check that the sheet shows "
                                    "this object before modelling from it.")
    arrays, meta = {}, {}
    cells = []
    view_ppms = []
    for view in VIEWS:
        rgb, mask = crops[view]
        arrays[f"rgb_{view}"] = rgb
        arrays[f"mask_{view}"] = mask
        arrays[f"extent_{view}"] = np.asarray(extents[view], np.float64)
        Image.fromarray(np.dstack([rgb, mask.astype(np.uint8) * 255]), "RGBA").save(out_dir / f"{view}.png")
        u0, u1, v0, v1 = extents[view]
        ppm = float(np.sqrt((mask.shape[1] / max(abs(u1 - u0), 1e-9)) * (mask.shape[0] / max(abs(v1 - v0), 1e-9))))
        view_ppms.append(ppm)
        meta[view] = {
            "path": str(out_dir / f"{view}.png"),
            "pixels": [int(mask.shape[1]), int(mask.shape[0])],
            "pixelsPerMetre": round(ppm, 1),
            "axes": list(AXES[view]),
            "extent": [round(float(v), 4) for v in extents[view]],
            "extentOrder": "world value at the left, right, bottom, top edge of the image",
        }
        cells.append(_ruler(view, rgb, mask, extents[view]))
    np.savez_compressed(out_dir / "views.npz", **arrays)
    cell = cells[0].size[0]
    grid = Image.new("RGB", (cell * 2, cell * 2), "white")
    for image, view in zip(cells, VIEWS):
        row, column = CELLS[view]
        grid.paste(image, (column * cell, row * cell))
    grid.save(out_dir / "rulers.png")
    result = {
        "dimensions": dims,
        "views": meta,
        "sourcePixelsPerMetre": round(float(np.mean(view_ppms)), 1) if view_ppms else None,
        "placeholders": made_up,
        "consistency": consistency,
        "rulersPath": str(out_dir / "rulers.png"),
        "dataPath": str(out_dir / "views.npz"),
        "frame": "Metres. X right, Y rear, Z up. Ground at Z=0, the bulk of the object centred on X=0 and Y=0. "
        "Boxes are (u0,v0,u1,v1) in each view's own axes: front and back (x,z), side (y,z), top (x,y).",
    }
    (out_dir / "views.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf8")
    return result
