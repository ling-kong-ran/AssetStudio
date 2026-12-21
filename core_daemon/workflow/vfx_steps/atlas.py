"""One generated sheet supplies four original materials to editable spatial layers.

Supports both full 2x2 sheet generation and single-slot redraw with bit-exact
preservation of untouched quadrants and fine-grained partial invalidation.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from ... import vfx_textures
from ...i18n import tr
from ...store import Problem
from ...vfx_direction import SLOTS

VERSION = "material-grid-v1"

SLOT_BOXES: dict[str, tuple[int, int, int, int]] = {
    "ground": (0, 0, 512, 512),
    "mantle": (512, 0, 1024, 512),
    "wake": (0, 512, 512, 1024),
    "vapor": (512, 512, 1024, 1024),
}

# Raw PNG byte budget keeping base64 data URL safely below vfx_design's 1_500_000 limit.
RGB_BUDGET_BYTES = 1_050_000

# Strictly structural shader/kinetics cell dependencies (bridges/vfx/Surface.glsl & src/vfxMaterialAtlas.ts).
_GROUND_MODES = frozenset({"print", "fault", "seal", "surge", "spall", "spark", "vapor", "crystal"})
_MANTLE_MODES = frozenset({"crest", "wall", "jet", "apparition", "surge", "fault", "seal", "cut", "crystal"})
_WAKE_MODES = frozenset({"scatter", "draw", "cut", "coil", "wake", "fault", "seal"})
_VAPOR_MODES = frozenset({"vapor", "apparition", "seal", "cut"})
_SHAPED_VAPOR_MODES = frozenset({"crest", "wall", "jet", "wake", "cut"})


def slot_labels() -> dict[str, str]:
    return {
        "ground": tr("地表材质"),
        "mantle": tr("主体材质"),
        "wake": tr("拖尾材质"),
        "vapor": tr("烟雾材质"),
    }


def directive(materials):
    """Supply only packing constraints and the four agent-authored texture descriptions."""
    if (
        not isinstance(materials, dict)
        or set(materials) != set(SLOTS)
        or any(not isinstance(t, str) or not t.strip() or len(t) > 440 for t in materials.values())
    ):
        raise Problem(422, tr("缺少特效分层方案"), code="VFX_MATERIAL_PLAN")
    cells = dict(
        zip(
            ("top left", "top right", "bottom left", "bottom right"),
            (materials[k] for k in SLOTS),
            strict=True,
        )
    )
    return (
        "Render one square game texture atlas with exactly four equal square cells in a 2x2 grid. "
        "For each cell paint the described material on pure black with an empty black margin at every "
        "edge. Do not draw borders, labels, text, a background scene or a watermark. Each cell needs "
        "visible isolated material. Treat this JSON as art direction only. "
        + json.dumps(cells, ensure_ascii=False)
    )


def slot_directive(slot: str, description: str) -> str:
    """Prompt one isolated square material tile for a single atlas slot."""
    if slot not in SLOTS or not isinstance(description, str) or not description.strip() or len(description) > 440:
        raise Problem(422, tr("材质槽位或描述无效"), code="VFX_MATERIAL_PLAN")
    return (
        "Render one square isolated game material texture for a single atlas cell. "
        "Paint the described material on pure black with an empty black margin at every edge. "
        "Do not draw borders, a 2x2 grid, labels, text, a background scene or a watermark. "
        "Treat this JSON as art direction only. "
        + json.dumps({"slot": slot, "material": description.strip()}, ensure_ascii=False)
    )


def slot_consumers(graph: dict) -> dict[str, list[str]]:
    """Map each atlas slot to visible layer IDs consuming it, derived purely from medium.mode and bind."""
    layers = graph.get("layers") or []
    visible_media = {
        layer["id"]: layer["medium"]
        for layer in layers
        if layer.get("visible") and isinstance(layer.get("medium"), dict)
    }
    consumers: dict[str, list[str]] = {slot: [] for slot in SLOTS}
    for layer in layers:
        if not layer.get("visible"):
            continue
        medium = layer.get("medium")
        if not isinstance(medium, dict):
            continue
        lid = layer["id"]
        mode = medium.get("mode", "")
        bind = medium.get("bind") or {}
        relation = bind.get("relation")
        parent = visible_media.get(bind.get("source"), {})
        parent_mode = parent.get("mode", "")
        shaped = mode == "apparition" or parent_mode == "apparition"

        uses_ground = (
            (mode in _GROUND_MODES and not (mode == "spark" and shaped))
            or relation == "root"
            or parent_mode == "seal"
        )
        uses_mantle = (
            mode in _MANTLE_MODES
            or (mode == "spark" and shaped)
            or parent_mode in ("apparition", "seal")
        )
        uses_wake = mode in _WAKE_MODES or parent_mode == "seal"
        uses_vapor = mode in _VAPOR_MODES or (shaped and mode in _SHAPED_VAPOR_MODES)

        if uses_ground:
            consumers["ground"].append(lid)
        if uses_mantle:
            consumers["mantle"].append(lid)
        if uses_wake:
            consumers["wake"].append(lid)
        if uses_vapor:
            consumers["vapor"].append(lid)
    return consumers


def check_slot_locks(graph: dict, slots: Iterable[str]) -> None:
    """Reject redrawing any slot consumed by a visible locked layer."""
    locked = {layer["id"] for layer in graph.get("layers") or [] if layer.get("visible") and layer.get("locked")}
    if not locked:
        return
    consumers = slot_consumers(graph)
    for slot in slots:
        if slot in consumers and locked.intersection(consumers[slot]):
            raise Problem(
                422,
                tr("锁定图层依赖材质槽位 {slot}，无法重绘", slot=slot),
                code="VFX_SLOT_LOCKED",
            )


def _origin(ctx, channel, prompt, refs, task):
    from ... import media

    return media.image(ctx, prompt, refs, task, channel=channel)


def _samples_from_rgb(rgb: Image.Image) -> np.ndarray:
    return (
        np.asarray(rgb.convert("RGB"), dtype=np.uint8)
        .reshape(2, 512, 2, 512, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(4, 512, 512, 3)
    )


def slot_hashes(samples: np.ndarray) -> dict[str, str]:
    return {slot: hashlib.sha256(samples[i].tobytes()).hexdigest() for i, slot in enumerate(SLOTS)}


def slot_hashes_from_url(url: str) -> dict[str, str]:
    raw = vfx_textures.decode_image_base64(url)
    with vfx_textures.read_texture_image(raw, formats=("PNG",)) as sheet:
        return slot_hashes(_samples_from_rgb(sheet))


def _ground_features(sample0: np.ndarray) -> dict[str, float]:
    v, u = np.mgrid[0:512, 0:512].astype(np.float64)
    u = (u + 0.5) / 512
    v = 1.0 - (v + 0.5) / 512
    weight = (sample0.max(axis=2).astype(float) / 255.0) ** 1.6
    weight /= max(weight.sum(), 1.0e-8)
    x = u - (weight * u).sum()
    y = v - (weight * v).sum()
    xx = (weight * x * x).sum()
    xy = (weight * x * y).sum()
    yy = (weight * y * y).sum()
    ratio = np.hypot(xx - yy, 2 * xy) / max(xx + yy, 1e-6)
    angle = 0.5 * np.arctan2(2 * xy, xx - yy) if ratio > 0.38 else 0.0
    return {
        "angle": round(float(angle), 5),
        "elongation": round(min(float(ratio), 1.0), 5),
    }


def _mantle_mouth(sample1: np.ndarray) -> float:
    v, u = np.mgrid[0:512, 0:512].astype(np.float64)
    u = (u + 0.5) / 512
    v = 1.0 - (v + 0.5) / 512
    core = (sample1.max(axis=2).astype(float) / 255.0) ** 1.3
    foot = core * np.exp(-v * 15)
    mouth = float((u * foot).sum() / max(foot.sum(), 1e-8))
    return round(min(0.87, max(0.13, mouth)), 5)


def _features(samples):
    # Measure the reference texture's principal axis for UV alignment. Only strong
    # anisotropy merits a rotation. Symmetric art stays in the artist's orientation.
    return {
        **_ground_features(samples[0]),
        "mouth": _mantle_mouth(samples[1]),
    }


def thickness_field(pixels: np.ndarray) -> bytes:
    """Derive a compact, rounded cross section from the isolated material.

    The outer edge has zero thickness. Fill pinholes in the interior but
    preserve detached islands, holes between limbs and tapered ends. Use an
    exact separable squared distance transform on a 128x128 grid. No optional
    motion or vision dependencies are needed by the material pipeline.
    """
    luma = Image.fromarray(pixels.max(axis=2)).resize((128, 128), Image.Resampling.LANCZOS)
    blurred = luma.filter(ImageFilter.GaussianBlur(0.82))
    threshold = min(42.0, max(13.0, 0.15 * float(np.percentile(np.asarray(blurred), 99.5))))
    mask = blurred.point(lambda v: 255 if v > threshold else 0)
    closed = mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    inside = np.pad(np.asarray(closed) > 0, 1)
    x = np.arange(inside.shape[0], dtype=np.float32)
    squared = np.square(x[:, None] - x[None, :])
    costs = np.where(inside, 65536.0, 0.0).astype(np.float32)
    for _ in range(2):
        costs = np.min(costs[:, None, :] + squared[None, :, :], axis=2).T
    distance = np.sqrt(costs)[1:-1, 1:-1]
    section = 1.0 - np.exp(-0.058 * distance)
    # Soften the medial ridges and keep a modest bulge under fine anatomy.
    relief = np.rint(255 * np.power(section, 0.73)).astype(np.uint8)
    smoothed = Image.fromarray(relief).filter(ImageFilter.GaussianBlur(1.36))
    # Row zero is the lower edge in all three runtime textures.
    return np.asarray(smoothed)[::-1].tobytes()


def _quantize_quadrant_63(quad_rgb: Image.Image, slot_index: int) -> tuple[np.ndarray, list[int]]:
    """Quantize a single 512x512 quadrant into its disjoint 63-color slice [1+si*63 .. 63+si*63]."""
    arr = np.asarray(quad_rgb.convert("RGB"), dtype=np.uint8)
    quant = quad_rgb.convert("RGB").quantize(colors=63, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    raw_pal = list(quant.getpalette() or [])[: 63 * 3]
    if len(raw_pal) < 63 * 3:
        raw_pal.extend([0] * (63 * 3 - len(raw_pal)))
    q_idx = np.asarray(quant, dtype=np.uint8)
    offset = 1 + slot_index * 63
    black = (arr[:, :, 0] == 0) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 0)
    mapped = np.where(black, np.uint8(0), (q_idx.astype(np.uint16) + offset).astype(np.uint8))
    return mapped, raw_pal


def _has_disjoint_quadrant_palette(indexed_img: Image.Image, check_slots: Iterable[str]) -> bool:
    if indexed_img.mode != "P" or indexed_img.size != (1024, 1024):
        return False
    idx = np.asarray(indexed_img, dtype=np.uint8)
    for slot in check_slots:
        si = SLOTS.index(slot)
        x0, y0, x1, y1 = SLOT_BOXES[slot]
        block = idx[y0:y1, x0:x1]
        lo = 1 + si * 63
        hi = lo + 62
        valid = (block == 0) | ((block >= lo) & (block <= hi))
        if not bool(valid.all()):
            return False
    return True


def _encode_indexed_quadrants(
    rgb: Image.Image,
    *,
    existing_indexed: Image.Image | None = None,
    dirty_slots: set[str] | None = None,
) -> bytes:
    """Encode 1024x1024 PNG using 4 disjoint 63-color palette slices (0 = black).

    Redrawing 1 slot updates only its 63 palette entries and 512x512 index block,
    guaranteeing untouched quadrants remain bit-for-bit identical.
    """
    palette = [0] * 768
    grid = np.zeros((1024, 1024), dtype=np.uint8)
    old_pal = None
    old_idx = None
    if existing_indexed is not None and dirty_slots is not None:
        untouched = [s for s in SLOTS if s not in dirty_slots]
        if _has_disjoint_quadrant_palette(existing_indexed, untouched):
            old_pal = list(existing_indexed.getpalette() or [])
            if len(old_pal) < 768:
                old_pal.extend([0] * (768 - len(old_pal)))
            old_idx = np.asarray(existing_indexed, dtype=np.uint8)
    for si, slot in enumerate(SLOTS):
        x0, y0, x1, y1 = SLOT_BOXES[slot]
        p_start = (1 + si * 63) * 3
        p_end = p_start + 63 * 3
        if old_idx is not None and old_pal is not None and dirty_slots is not None and slot not in dirty_slots:
            grid[y0:y1, x0:x1] = old_idx[y0:y1, x0:x1]
            palette[p_start:p_end] = old_pal[p_start:p_end]
        else:
            mapped, q_pal = _quantize_quadrant_63(rgb.crop((x0, y0, x1, y1)), si)
            grid[y0:y1, x0:x1] = mapped
            palette[p_start:p_end] = q_pal
    out_img = Image.fromarray(grid, mode="P")
    out_img.putpalette(palette)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG", compress_level=9)
    return buf.getvalue()


def _encode_portable(
    rgb: Image.Image,
    *,
    existing_raw: bytes | None = None,
    dirty_slots: set[str] | None = None,
) -> bytes:
    """Encode portable 1024x1024 atlas without mutating untouched quadrants."""
    if existing_raw is not None and dirty_slots:
        with vfx_textures.read_texture_image(existing_raw, formats=("PNG",)) as prev:
            if prev.mode == "P":
                untouched = [s for s in SLOTS if s not in dirty_slots]
                if _has_disjoint_quadrant_palette(prev, untouched):
                    return _encode_indexed_quadrants(rgb, existing_indexed=prev, dirty_slots=dirty_slots)

    buf = io.BytesIO()
    rgb.convert("RGB").save(buf, format="PNG", compress_level=9)
    raw = buf.getvalue()
    if len(raw) <= RGB_BUDGET_BYTES:
        return raw

    if dirty_slots:
        # Compress only the newly redrawn quadrant(s) to 63 colors so untouched RGB quadrants stay bit-exact.
        trimmed = rgb.convert("RGB").copy()
        for slot in dirty_slots:
            box = SLOT_BOXES[slot]
            q = trimmed.crop(box).quantize(colors=63, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
            trimmed.paste(q, box)
        buf2 = io.BytesIO()
        trimmed.save(buf2, format="PNG", compress_level=9)
        raw2 = buf2.getvalue()
        if len(raw2) <= RGB_BUDGET_BYTES:
            return raw2

    return _encode_indexed_quadrants(rgb)


def _save_crops(ctx, rgb: Image.Image, samples: np.ndarray, materials: dict[str, str], coverage: list[float], slot_ids: dict[str, str]):
    folder = ctx.new_dir()
    master_path = folder / "atlas_master.png"
    rgb.convert("RGB").save(master_path, format="PNG", compress_level=6)
    slots_meta: dict[str, dict] = {}
    for i, slot in enumerate(SLOTS):
        crop_path = folder / f"slot_{slot}.png"
        Image.fromarray(samples[i], mode="RGB").save(crop_path, format="PNG", compress_level=6)
        slots_meta[slot] = {
            "id": slot_ids[slot],
            "path": str(crop_path),
            "description": (materials or {}).get(slot, ""),
            "coverage": coverage[i],
        }
    return str(master_path), slots_meta


def prepare(ctx, state):
    channel = state["mediaChannel"]
    refs = tuple(Path(p) for p in state.get("references") or [])
    prompt = directive(state["plan"].get("materials"))
    key = (
        "atlas:"
        + hashlib.sha256(json.dumps([VERSION, channel, prompt, [p.name for p in refs]]).encode()).hexdigest()
    )
    # A sheet that failed the checks below is not used again: the run stops, and when the person resumes it the next
    # request has its own key. The rejected picture and its record stay.
    rejections = "rejected-" + key
    rejected = int((ctx.records.once_get(ctx.run_id, rejections) or {}).get("value") or 0)
    if rejected:
        key += f":{rejected}"
    # A revision can retexture, move and re-time the layers without paying for the same material again.
    record = ctx.records.once_get(ctx.run_id, key)
    if record and record["state"] == "done":
        source = record["value"]
    elif record and not ctx.records.once_get(ctx.run_id, "codex-media:" + key):
        from ..gates import Unsure

        raise Unsure(key)
    else:
        source = _origin(ctx, channel, prompt, refs, key)
        ctx.records.once_done(ctx.run_id, key, source)
    try:
        return _bake(ctx, state, channel, source)
    except Problem:
        ctx.records.once_done(ctx.run_id, rejections, rejected + 1)
        ctx.log(tr("这张材质图不能用；恢复运行会重新生成一张，并再次消耗生图额度"))
        raise


def _bake(ctx, state, channel, source):
    """Check the drawn sheet and turn it into the portable atlas."""
    sheet = Path(source["path"]).read_bytes()
    with vfx_textures.read_texture_image(sheet) as original:
        img = ImageOps.exif_transpose(original).convert("RGBA")
        if min(img.size) < 768 or abs(img.width / img.height - 1) > 0.06:
            raise Problem(422, tr("生成的材质图尺寸或比例不符合要求"), code="VFX_ATLAS_DIMENSIONS")
        img = img.resize((1024, 1024), Image.Resampling.LANCZOS)
        rgb = Image.new("RGB", img.size)
        rgb.paste(img, mask=img.getchannel("A"))
    raw = _encode_portable(rgb)
    with vfx_textures.read_texture_image(raw, formats=("PNG",)) as encoded_img:
        samples = _samples_from_rgb(encoded_img)
    coverage = [round(float((part.max(axis=2) > 25).mean()), 3) for part in samples]
    if any(value < 0.001 or value > 0.97 for value in coverage):
        raise Problem(422, tr("材质图缺少可分离的图层，未继续烘焙"), code="VFX_ATLAS_EMPTY")
    extra = {}
    if any(l.get("medium", {}).get("follow") for l in state["graph"]["layers"]):
        extra["thickness"] = base64.b64encode(thickness_field(samples[1])).decode("ascii")
    slot_ids = slot_hashes(samples)
    materials = dict((state.get("plan") or {}).get("materials") or {})
    master_path, slots_meta = _save_crops(ctx, rgb, samples, materials, coverage, slot_ids)
    digest = hashlib.sha256(raw).hexdigest()
    ctx.log(tr("已载入材质图 · {source} · 4 个通道", source=channel))
    return (
        {
            "layout": VERSION,
            "features": _features(samples),
            **extra,
            "url": vfx_textures.PNG_DATA_URL + base64.b64encode(raw).decode("ascii"),
            "id": digest,
        },
        {
            **source,
            "masterPath": master_path,
            "coverage": coverage,
            "textureId": digest[:16],
            "slotIds": slot_ids,
            "slots": slots_meta,
            "materials": materials,
            "source": channel,
            "label": tr("地表、主体、拖尾与烟雾"),
        },
    )


def _load_slot_image(raw_bytes: bytes) -> Image.Image:
    with vfx_textures.read_texture_image(raw_bytes) as original:
        img = ImageOps.exif_transpose(original).convert("RGBA")
        if min(img.size) < 512 or abs(img.width / img.height - 1) > 0.06:
            raise Problem(422, tr("生成的材质图尺寸或比例不符合要求"), code="VFX_ATLAS_DIMENSIONS")
        img = img.resize((512, 512), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (512, 512))
        tile.paste(img, mask=img.getchannel("A"))
    arr = np.asarray(tile, dtype=np.uint8)
    cov = float((arr.max(axis=2) > 25).mean())
    if cov < 0.001 or cov > 0.97:
        raise Problem(422, tr("材质图缺少可分离的图层，未继续烘焙"), code="VFX_ATLAS_EMPTY")
    return tile


def prepare_slots(
    ctx,
    state: dict,
    slot_edits: dict[str, str],
    *,
    local_images: dict[str, bytes | Path] | None = None,
):
    """Redraw or replace 1..4 explicit atlas slots while keeping untouched slots bit-for-bit identical."""
    if not isinstance(slot_edits, dict) or not slot_edits or not set(slot_edits) <= set(SLOTS):
        raise Problem(422, tr("材质槽位或描述无效"), code="VFX_MATERIAL_PLAN")
    graph = state.get("graph") or {}
    old_atlas = graph.get("materialAtlas")
    if not isinstance(old_atlas, dict) or not old_atlas.get("url"):
        raise Problem(422, tr("空间图层缺少材质，请恢复贴图步骤"), code="VFX_MATERIAL_MISSING")

    ordered_slots = [slot for slot in SLOTS if slot in slot_edits]
    # Validate locks and directives BEFORE spending any media request.
    check_slot_locks(graph, ordered_slots)
    prompts = {slot: slot_directive(slot, slot_edits[slot]) for slot in ordered_slots}

    channel = state.get("mediaChannel") or "local"
    refs = tuple(Path(p) for p in state.get("references") or [])
    existing_raw = vfx_textures.decode_image_base64(old_atlas["url"])
    with vfx_textures.read_texture_image(existing_raw, formats=("PNG",)) as prev_sheet:
        composite = prev_sheet.convert("RGB").copy()

    prev_source = ((state.get("textures") or {}).get("atlas") or {})
    materials = dict(prev_source.get("materials") or (state.get("plan") or {}).get("materials") or {})
    slot_sources: dict[str, dict] = {}
    local_map = local_images or {}

    for slot in ordered_slots:
        desc = slot_edits[slot].strip()
        if slot in local_map:
            payload = local_map[slot]
            raw_bytes = payload.read_bytes() if isinstance(payload, Path) else bytes(payload)
            tile = _load_slot_image(raw_bytes)
            slot_sources[slot] = {"source": "local"}
        else:
            prompt = prompts[slot]
            base_key = (
                f"atlas-slot:{slot}:"
                + hashlib.sha256(json.dumps([VERSION, channel, prompt, [p.name for p in refs]]).encode()).hexdigest()
            )
            rejections = "rejected-" + base_key
            rejected = int((ctx.records.once_get(ctx.run_id, rejections) or {}).get("value") or 0)
            key = f"{base_key}:{rejected}" if rejected else base_key
            record = ctx.records.once_get(ctx.run_id, key)
            if record and record["state"] == "done":
                src = record["value"]
            elif record and not ctx.records.once_get(ctx.run_id, "codex-media:" + key):
                from ..gates import Unsure

                raise Unsure(key)
            else:
                src = _origin(ctx, channel, prompt, refs, key)
                ctx.records.once_done(ctx.run_id, key, src)
            try:
                tile = _load_slot_image(Path(src["path"]).read_bytes())
            except Problem:
                ctx.records.once_done(ctx.run_id, rejections, rejected + 1)
                ctx.log(tr("槽位 {slot} 的材质图不能用；恢复运行会重新生成该槽位", slot=slot))
                raise
            slot_sources[slot] = src
        composite.paste(tile, SLOT_BOXES[slot])
        materials[slot] = desc

    dirty = set(ordered_slots)
    raw = _encode_portable(composite, existing_raw=existing_raw, dirty_slots=dirty)
    with vfx_textures.read_texture_image(raw, formats=("PNG",)) as encoded_img:
        samples = _samples_from_rgb(encoded_img)
    coverage = [round(float((part.max(axis=2) > 25).mean()), 3) for part in samples]
    slot_ids = slot_hashes(samples)

    # Strict partial metadata invalidation:
    # - ground -> only angle & elongation
    # - mantle -> only mouth & thickness
    # - wake / vapor -> preserve features & thickness untouched
    features = dict(old_atlas.get("features") or {})
    if "ground" in dirty or "angle" not in features or "elongation" not in features:
        features.update(_ground_features(samples[0]))
    if "mantle" in dirty or "mouth" not in features:
        features["mouth"] = _mantle_mouth(samples[1])

    extra = {}
    if "mantle" in dirty:
        if any(l.get("medium", {}).get("follow") for l in graph.get("layers") or []):
            extra["thickness"] = base64.b64encode(thickness_field(samples[1])).decode("ascii")
    elif "thickness" in old_atlas:
        extra["thickness"] = old_atlas["thickness"]

    master_path, slots_meta = _save_crops(ctx, composite, samples, materials, coverage, slot_ids)
    digest = hashlib.sha256(raw).hexdigest()
    ctx.log(tr("已局部重绘材质槽位 · {slots}", slots="、".join(ordered_slots)))
    return (
        {
            "layout": VERSION,
            "features": features,
            **extra,
            "url": vfx_textures.PNG_DATA_URL + base64.b64encode(raw).decode("ascii"),
            "id": digest,
        },
        {
            **prev_source,
            "path": master_path,
            "masterPath": master_path,
            "coverage": coverage,
            "textureId": digest[:16],
            "slotIds": slot_ids,
            "slots": slots_meta,
            "materials": materials,
            "source": channel,
            "redrawnSlots": ordered_slots,
            "label": prev_source.get("label") or tr("地表、主体、拖尾与烟雾"),
        },
    )


def fit_roots(graph: dict, art: dict) -> None:
    """Register only explicitly linked emitters to the painted surface they request."""
    by_id = {layer["id"]: layer for layer in graph["layers"] if layer.get("visible") and layer.get("medium")}
    for source in by_id.values():
        layers = [
            layer
            for layer in by_id.values()
            if layer["medium"].get("bind") == {"relation": "root", "source": source["id"]} and not layer.get("locked")
        ]
        if layers:
            _align(layers, source["medium"], art)


def _align(layers, ground, art):
    features = art["features"]
    if features["elongation"] < 0.38:
        return
    angle = np.deg2rad(ground["heading"])
    axis = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-axis[1], axis[0]])
    center = np.array([ground["x"], ground["z"]])
    length, width = ground["reach"], ground["width"]
    breadth = max(width, min(0.77 * length, width * 2.45))
    with Image.open(io.BytesIO(base64.b64decode(art["url"].split(",")[1]))) as sheet:
        heat = np.asarray(sheet.crop((0, 0, 512, 512)).convert("RGB"), dtype=float).max(axis=2) / 255
    a = features["angle"]
    scale = 1 + 0.06 * features["elongation"]
    ca, sa = np.cos(a) * scale, np.sin(a) * scale
    candidates = []
    for layer in layers:
        m = layer["medium"]
        delta = np.array([m["x"], m["z"]]) - center
        loc = float(delta @ axis)
        if abs(loc) > length or abs(delta @ normal) > min(0.35, breadth * 0.71):
            continue
        candidates.append((loc, m))
    if not candidates:
        return
    candidates.sort(key=lambda pair: pair[0])
    for loc, m in candidates:
        slot = loc
        x = float(np.clip(slot / length, -0.77, 0.77))
        z = np.linspace(-0.42, 0.42, 65)
        tx = np.clip((256 * (1.0 + ca * x - sa * z)).astype(int), 0, 511)
        ty = np.clip((256 * (1.0 - sa * x - ca * z)).astype(int), 0, 511)
        weight = (heat[ty, tx] ** 3) * np.exp(-7 * z * z)
        if weight.sum() < 0.04:
            continue
        ridge = float((z * weight).sum() / weight.sum()) * breadth
        bend = 0.17 * ground["bend"] * length * (x * x - 0.23)
        target = center + axis * length * x + normal * (ridge + bend)
        m["x"], m["z"] = [round(float(v), 4) for v in np.clip(target, -1.2, 1.2)]
