"""Host-side orchestration for the six-stage Standard Material Process (Authored, Not Picked).

Bridges `core_daemon` (single_asset, deliver, MCP tools) with `core_daemon/data/materials.json`
(layer-type & mask-source vocabulary only), `core_daemon/scripts/studio_bakes.py`,
`core_daemon/scripts/studio_materials.py`, `core_daemon/scripts/studio_painted_surface.py`,
and Blender bridges.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
MATERIALS_JSON = Path(__file__).resolve().parent / "data" / "materials.json"
GAME_BUDGETS_JSON = Path(__file__).resolve().parent / "data" / "game_budgets.json"

_DEFAULT_MATERIAL_CHECK_BUDGETS: dict[str, float] = {
    "directionConfidenceMin": 0.45,
    "directionAnisotropyMin": 0.25,
    "directionalLayerCropConfidenceMin": 0.15,
    "gridOrthogonalPeakRatioMin": 0.35,
    "structurePresenceGradMin": 0.014,
    "renderedStructurePresenceGradMin": 0.002,
    "singleFeatureMaxCoverage": 0.50,
    "singleFeatureMinAspect": 3.2,
    "singleFeatureMinComponentFraction": 0.75,
    "maxDeltaE": 12.0,
    "maxOrientationDiffDeg": 20.0,
    "minPeriodRatio": 0.42,
    "maxPeriodRatio": 2.40,
}


def load_material_check_budgets() -> dict[str, float]:
    """Read material-check thresholds from `core_daemon/data/game_budgets.json`."""
    out = dict(_DEFAULT_MATERIAL_CHECK_BUDGETS)
    if GAME_BUDGETS_JSON.is_file():
        data = json.loads(GAME_BUDGETS_JSON.read_text(encoding="utf-8"))
        mc = data.get("materialCheck")
        if isinstance(mc, dict):
            for k, v in mc.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    out[k] = float(v)
    return out


def _import_studio_materials():
    sdir = str(SCRIPTS_DIR)
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    import studio_materials

    return studio_materials


def get_material_vocabulary() -> dict[str, Any]:
    """Return the product's layer-type and mask-source vocabulary schema (zero ready-made stacks)."""
    return _import_studio_materials().load_vocabulary()


def list_layer_types() -> list[str]:
    return _import_studio_materials().list_layer_types()


def list_mask_sources() -> list[str]:
    return _import_studio_materials().list_mask_sources()


def validate_authored_materials(
    materials: Any,
    *,
    required_parts: list[str] | set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Strictly validate an agent-authored per-part `materials` dict.

    Rejects selection by stack/preset name, missing required parameters, out-of-range values,
    and (when `required_parts` is supplied) any part lacking an authored material stack.
    """
    sm = _import_studio_materials()
    return sm.validate_authored_plan(materials, required_parts=required_parts)


# ---------------------------------------------------------------------------
# Per-Part Concept Check & Send-Back Gate
# ---------------------------------------------------------------------------

def _load_rgb_u8(img_or_path: str | Path | np.ndarray) -> np.ndarray:
    rgb, _ = _load_rgb_and_mask(img_or_path)
    return rgb


def _load_rgb_and_mask(
    img_or_path: str | Path | np.ndarray,
    explicit_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load RGB uint8 image plus optional part-region mask (from RGBA alpha channel and/or `explicit_mask`)."""
    alpha_mask: np.ndarray | None = None
    if isinstance(img_or_path, np.ndarray):
        arr = img_or_path
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr.astype(np.float32) * (255.0 if float(arr.max()) <= 1.01 else 1.0)), 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] >= 4:
            a = arr[:, :, 3] > 127
            if not a.all():
                alpha_mask = a
        rgb = arr[:, :, :3]
    else:
        from PIL import Image

        with Image.open(img_or_path) as im:
            if "A" in im.getbands():
                rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
                a = rgba[:, :, 3] > 127
                if not a.all():
                    alpha_mask = a
                rgb = rgba[:, :, :3]
            else:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    if explicit_mask is not None:
        em = np.asarray(explicit_mask, dtype=bool)
        mask = (em & alpha_mask) if alpha_mask is not None else em
    else:
        mask = alpha_mask
    return rgb, mask


def save_masked_concept_crop(
    rgb_u8: str | Path | np.ndarray,
    mask: np.ndarray,
    out_path: str | Path,
    *,
    bg_rgb: tuple[int, int, int] = (24, 26, 30),
    pad: int = 4,
    crop_to_bbox: bool = False,
) -> dict[str, Any]:
    """Mask a concept crop to the part's region, write an RGBA PNG, and return measurements + path."""
    sm = _import_studio_materials()
    rgb = _load_rgb_u8(rgb_u8)
    masked_rgba, _, sub_m = sm.mask_concept_crop(rgb, mask, bg_rgb=bg_rgb, pad=pad, crop_to_bbox=crop_to_bbox)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(sm.encode_png_rgba(masked_rgba))
    meas = sm.measure_crop_appearance(masked_rgba[:, :, :3], sub_m)
    meas["conceptCropPath"] = str(out)
    meas["maskCoverage"] = round(float(sub_m.mean()), 4)
    return meas


def _orientation_diff_deg(a_deg: float, b_deg: float) -> float:
    """Smallest angular difference between two undirected 180-deg line orientations."""
    d = abs((float(a_deg) - float(b_deg)) % 180.0)
    return min(d, 180.0 - d)


def choose_check_swatch_shape(crop_measurement: dict[str, Any] | None) -> dict[str, Any]:
    """Select the check-render swatch shape from a crop's measured mask shape.

    A single elongated feature (light strip, pipe, trim line — decided by coverage and shape,
    never material type) is rendered on an elongated bar tilted to its own long-axis direction;
    other parts are rendered on a standard near-square bevelled panel.
    """
    shape = (crop_measurement or {}).get("shape") or {}
    if shape.get("singleElongatedFeature"):
        aspect = float(np.clip(float(shape.get("aspectRatio") or 6.0), 4.0, 7.5))
        long_deg = shape.get("longAxisDeg")
        if long_deg is None:
            st = (crop_measurement or {}).get("structure") or {}
            long_deg = st.get("dominantDirectionDeg")
        return {
            "shape": "bar",
            "aspectRatio": round(aspect, 2),
            "longAxisDeg": round(float(long_deg if long_deg is not None else 90.0), 1),
        }
    return {"shape": "panel", "aspectRatio": 1.0, "longAxisDeg": None}


def check_part_against_crop(
    part_name: str,
    rendered_rgb: str | Path | np.ndarray,
    crop_rgb: str | Path | np.ndarray,
    *,
    rendered_mask: np.ndarray | None = None,
    crop_mask: np.ndarray | None = None,
    rendered_path: str | None = None,
    crop_path: str | None = None,
    authored_stack: dict[str, Any] | None = None,
    unlit_base_rgb: str | Path | np.ndarray | None = None,
    emission_rgb: str | Path | np.ndarray | None = None,
    emissive_strength: float | None = None,
    has_directional_layer: bool | None = None,
    intended_difference: str | None = None,
    max_delta_e: float | None = None,
    max_orientation_diff_deg: float | None = None,
    min_period_ratio: float | None = None,
    max_period_ratio: float | None = None,
    direction_confidence_min: float | None = None,
    direction_anisotropy_min: float | None = None,
) -> dict[str, Any]:
    """Compare one neutral-lit rendered part against its concept crop.

    Checks ONLY:
      1. Colour on the lit, shadow-free part of the crop (CIE Delta E). For emissive parts, measures
         colour from the unclipped emission colour and unlit base rather than a lit render that clips to white.
      2. For a single elongated feature (decided by coverage & shape): long-axis direction only, never period.
      3. For surfaces with clear crop direction (confidence/anisotropy above budget thresholds) or an explicit
         directional pattern layer (`planks`, `stripes`, etc.): direction and spatial period.
      4. For grid-like and isotropic surfaces: colour and the presence of surface structure only.
    No brightness-range or raw-lightness criterion is applied (concept crops carry painted light & shadow).
    """
    sm = _import_studio_materials()
    budgets = load_material_check_budgets()
    eff_max_de = float(budgets["maxDeltaE"] if max_delta_e is None else max_delta_e)
    eff_max_orient = float(budgets["maxOrientationDiffDeg"] if max_orientation_diff_deg is None else max_orientation_diff_deg)
    eff_min_pr = float(budgets["minPeriodRatio"] if min_period_ratio is None else min_period_ratio)
    eff_max_pr = float(budgets["maxPeriodRatio"] if max_period_ratio is None else max_period_ratio)
    dir_conf_min = float(budgets["directionConfidenceMin"] if direction_confidence_min is None else direction_confidence_min)
    dir_aniso_min = float(budgets["directionAnisotropyMin"] if direction_anisotropy_min is None else direction_anisotropy_min)
    dir_layer_conf_min = float(budgets["directionalLayerCropConfidenceMin"])
    grid_orth_min = float(budgets["gridOrthogonalPeakRatioMin"])
    struct_grad_min = float(budgets["structurePresenceGradMin"])
    rend_struct_grad_min = float(budgets["renderedStructurePresenceGradMin"])

    rend_u8, eff_rend_mask = _load_rgb_and_mask(rendered_rgb, rendered_mask)
    crop_u8, eff_crop_mask = _load_rgb_and_mask(crop_rgb, crop_mask)

    meas_kw = dict(
        direction_confidence_min=dir_conf_min,
        direction_anisotropy_min=dir_aniso_min,
        grid_orthogonal_peak_ratio_min=grid_orth_min,
        single_feature_max_coverage=float(budgets["singleFeatureMaxCoverage"]),
        single_feature_min_aspect=float(budgets["singleFeatureMinAspect"]),
        single_feature_min_component_fraction=float(budgets["singleFeatureMinComponentFraction"]),
    )
    m_crop = sm.measure_crop_appearance(crop_u8, eff_crop_mask, **meas_kw)
    m_rend = sm.measure_crop_appearance(rend_u8, eff_rend_mask, **meas_kw)

    reasons: list[str] = []

    # 1. Dominant colour CIE Delta E
    # For emissive parts, measure colour from the unclipped emission colour and unlit base,
    # never from a lit render that clips high-strength emission to pure white.
    crop_hex = m_crop.get("measuredHex")
    rend_hex = m_rend.get("measuredHex")
    crop_pal = list(m_crop.get("dominantPalette") or ([crop_hex] if crop_hex else []))
    rend_pal = list(m_rend.get("dominantPalette") or ([rend_hex] if rend_hex else []))
    color_source = "lit_render"
    emission_hex: str | None = None
    unlit_base_hex: str | None = None

    is_emissive = (
        bool(sm.is_emissive_part_stack(authored_stack))
        if authored_stack is not None
        else bool(emission_rgb is not None and (emissive_strength is None or float(emissive_strength) >= 1.0))
    )
    if is_emissive:
        ub_u8 = _load_rgb_u8(unlit_base_rgb) if unlit_base_rgb is not None else None
        em_u8 = _load_rgb_u8(emission_rgb) if emission_rgb is not None else None
        em_meas = sm.measure_emissive_part_color(
            authored_stack,
            unlit_base_rgb=ub_u8,
            emission_rgb=em_u8,
            mask=eff_rend_mask,
            emissive_strength=emissive_strength,
        )
        if em_meas and em_meas.get("measuredHex"):
            rend_hex = em_meas["measuredHex"]
            rend_pal = list(em_meas.get("dominantPalette") or [rend_hex])
            color_source = str(em_meas.get("source") or "emission_and_unlit_base")
            emission_hex = em_meas.get("emissionHex")
            unlit_base_hex = em_meas.get("unlitBaseHex")

    if crop_hex and rend_hex:
        de_lit = sm.cie_delta_e(sm.hex_to_srgb(crop_hex), sm.hex_to_srgb(rend_hex))
        # Also evaluate bidirectional palette match (important for two-tone striped/hazard parts!)
        if len(crop_pal) >= 2 and len(rend_pal) >= 2:
            c_to_r = [
                min(sm.cie_delta_e(sm.hex_to_srgb(ch), sm.hex_to_srgb(rh)) for rh in rend_pal)
                for ch in crop_pal[:2]
            ]
            r_to_c = [
                min(sm.cie_delta_e(sm.hex_to_srgb(rh), sm.hex_to_srgb(ch)) for ch in crop_pal)
                for rh in rend_pal[:2]
            ]
            de_pal = float(max(np.mean(c_to_r), np.mean(r_to_c)))
            eff_de = min(de_lit, de_pal)
        elif len(crop_pal) >= 2 and len(rend_pal) == 1:
            # Crop has two distinct dominant colours (e.g. green & cream awning) but render is monochrome!
            c_to_r = [sm.cie_delta_e(sm.hex_to_srgb(ch), sm.hex_to_srgb(rend_pal[0])) for ch in crop_pal[:2]]
            eff_de = max(de_lit, float(max(c_to_r)))
        else:
            eff_de = de_lit
    else:
        eff_de = 100.0
        reasons.append(f"Part '{part_name}': unable to sample visible pixels for colour comparison")

    if eff_de > eff_max_de:
        reasons.append(
            f"Part '{part_name}': dominant colour mismatch (CIE deltaE={eff_de:.2f} > {eff_max_de:.1f}; "
            f"rendered {rend_hex} {rend_pal} vs concept {crop_hex} {crop_pal})"
        )

    # 2. Structure & direction check
    cs = m_crop["structure"]
    rs = m_rend["structure"]
    crop_shape = m_crop.get("shape") or {}
    rend_shape = m_rend.get("shape") or {}
    is_single_feature = bool(crop_shape.get("singleElongatedFeature"))
    orient_diff: float | None = None
    period_ratio: float | None = None
    stack_has_dir = (
        bool(has_directional_layer)
        if has_directional_layer is not None
        else sm.stack_has_directional_layer(authored_stack)
    )
    cs_ang = cs.get("dominantDirectionDeg") if cs.get("dominantDirectionDeg") is not None else cs.get("orientationDeg")
    rs_ang = rs.get("dominantDirectionDeg") if rs.get("dominantDirectionDeg") is not None else rs.get("orientationDeg")
    cs_conf = float(cs.get("confidence", 0.0))
    cs_aniso = float(cs.get("anisotropy", 0.0))
    rs_conf = float(rs.get("confidence", 0.0))
    crop_is_grid = bool(cs.get("isGridLike"))

    if is_single_feature:
        # Single elongated feature (light strip, pipe, trim line — decided by coverage & shape):
        # check colour and long-axis direction ONLY, never spatial period.
        crop_long = crop_shape.get("longAxisDeg") if crop_shape.get("longAxisDeg") is not None else cs_ang
        rend_long = (
            rend_shape.get("longAxisDeg")
            if (rend_shape.get("isElongated") and rend_shape.get("longAxisDeg") is not None)
            else rs_ang
        )
        if crop_long is not None:
            if rend_long is None:
                reasons.append(
                    f"Part '{part_name}': single elongated feature crop has long-axis direction "
                    f"{crop_long:.1f} deg, but rendered part has no detectable long-axis direction"
                )
            else:
                orient_diff = _orientation_diff_deg(crop_long, rend_long)
                if orient_diff > eff_max_orient:
                    reasons.append(
                        f"Part '{part_name}': single-feature long-axis direction mismatch "
                        f"(rendered {rend_long:.1f} deg vs concept {crop_long:.1f} deg, "
                        f"error={orient_diff:.1f} deg > {eff_max_orient:.1f} deg)"
                    )
    else:
        # Compare direction ONLY when the crop has clear direction above budget thresholds
        # (confidence >= 0.45 or anisotropy >= 0.25, and not an orthogonal grid) OR when the
        # authored stack explicitly declares a directional pattern layer (planks, stripes, etc.).
        crop_has_direction = (
            (not crop_is_grid)
            and (cs_ang is not None)
            and (cs_conf >= dir_conf_min or cs_aniso >= dir_aniso_min)
        )
        should_check_dir = crop_has_direction or (
            stack_has_dir and cs_ang is not None and cs_conf >= dir_layer_conf_min
        )

        if should_check_dir and cs_ang is not None:
            if rs_ang is None or (not rs.get("hasStructure") and rs_conf < dir_layer_conf_min):
                reasons.append(
                    f"Part '{part_name}': concept crop has directional structure "
                    f"(direction={cs_ang:.1f} deg, confidence={cs_conf:.2f}, anisotropy={cs_aniso:.2f}), "
                    f"but rendered part lacks matching directional lines (confidence={rs_conf:.2f})"
                )
            else:
                orient_diff = _orientation_diff_deg(cs_ang, rs_ang)
                if orient_diff > eff_max_orient:
                    reasons.append(
                        f"Part '{part_name}': structure direction mismatch "
                        f"(rendered {rs_ang:.1f} deg vs concept {cs_ang:.1f} deg [conf={cs_conf:.2f}], "
                        f"error={orient_diff:.1f} deg > {eff_max_orient:.1f} deg)"
                    )
                # Compare normalized period (period / image_size) when crop has confident periodic lines
                if (cs.get("hasStructure") or cs_conf >= dir_conf_min) and cs.get("periodPx") and rs.get("periodPx"):
                    c_norm_p = float(cs["periodPx"]) / max(float(min(crop_u8.shape[:2])), 1.0)
                    r_norm_p = float(rs["periodPx"]) / max(float(min(rend_u8.shape[:2])), 1.0)
                    if c_norm_p > 1e-4:
                        period_ratio = r_norm_p / c_norm_p
                        if not (eff_min_pr <= period_ratio <= eff_max_pr):
                            reasons.append(
                                f"Part '{part_name}': structure period mismatch "
                                f"(ratio={period_ratio:.2f} outside [{eff_min_pr:.2f}, {eff_max_pr:.2f}])"
                            )
        else:
            # Grid-like or isotropic surface: compare colour and presence of structure only (no direction angle).
            cs_grad = float(cs.get("gradientStrength", 0.0))
            rs_grad = float(rs.get("gradientStrength", 0.0))
            if cs_grad >= struct_grad_min and (not rs.get("hasSurfaceDetail")) and rs_grad < rend_struct_grad_min:
                reasons.append(
                    f"Part '{part_name}': concept crop has surface structure "
                    f"(gradient={cs_grad:.4f}), but rendered surface is flat/featureless (gradient={rs_grad:.4f})"
                )

    raw_passed = len(reasons) == 0
    note = str(intended_difference).strip() if intended_difference else None
    passed = raw_passed or bool(note)

    return {
        "part": part_name,
        "passed": passed,
        "rawPassed": raw_passed,
        "reasons": reasons,
        "intendedDifference": note,
        "cropPath": str(crop_path) if crop_path else None,
        "renderedPath": str(rendered_path) if rendered_path else None,
        "metrics": {
            "deltaE": round(float(eff_de), 2),
            "cropHex": crop_hex,
            "renderedHex": rend_hex,
            "cropPalette": crop_pal,
            "renderedPalette": rend_pal,
            "colorSource": color_source,
            "emissionHex": emission_hex,
            "unlitBaseHex": unlit_base_hex,
            "cropShape": crop_shape,
            "renderedShape": rend_shape,
            "singleElongatedFeature": is_single_feature,
            "cropStructure": cs,
            "renderedStructure": rs,
            "orientationDiffDeg": round(float(orient_diff), 2) if orient_diff is not None else None,
            "periodRatio": round(float(period_ratio), 3) if period_ratio is not None else None,
            "cropMaskCoverage": round(float(eff_crop_mask.mean()), 4) if eff_crop_mask is not None else 1.0,
        },
    }


def check_duplicate_stacks(
    material_plan: dict[str, dict[str, Any]],
    part_crops: dict[str, str | Path | np.ndarray],
    *,
    crop_diff_delta_e: float = 8.0,
) -> list[dict[str, Any]]:
    """Reject outright whenever two parts that look different in the concept carry identical authored stacks."""
    sm = _import_studio_materials()
    by_fp: dict[str, list[str]] = {}
    for pname, entry in material_plan.items():
        if not isinstance(entry, dict) or not entry.get("layers"):
            continue
        fp = sm.layer_stack_fingerprint(entry)
        by_fp.setdefault(fp, []).append(pname)

    errors: list[dict[str, Any]] = []
    crop_meas_cache: dict[str, dict[str, Any]] = {}

    def _unpack_crop(src: Any) -> tuple[Any, np.ndarray | None, str | None]:
        if isinstance(src, dict):
            c_img = src.get("rgb") if src.get("rgb") is not None else src.get("rgbPath")
            c_path = src.get("rgbPath") or src.get("path")
            c_mask = None
            if src.get("mask") is not None:
                c_mask = np.asarray(src["mask"], dtype=bool)
            elif src.get("maskPath"):
                c_mask = _load_rgb_u8(src["maskPath"])[:, :, 0] > 127
            return c_img, c_mask, str(c_path) if c_path else None
        return src, None, str(src) if isinstance(src, (str, Path)) else None

    def _get_meas(pn: str) -> dict[str, Any] | None:
        if pn in crop_meas_cache:
            return crop_meas_cache[pn]
        src = part_crops.get(pn)
        if src is None:
            base = pn.split(":", 1)[0]
            src = part_crops.get(base)
        if src is None:
            return None
        c_img, c_mask, _ = _unpack_crop(src)
        u8, eff_m = _load_rgb_and_mask(c_img, c_mask)
        m = sm.measure_crop_appearance(u8, eff_m)
        crop_meas_cache[pn] = m
        return m

    for fp, parts in by_fp.items():
        if len(parts) < 2:
            continue
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                pa, pb = parts[i], parts[j]
                ma, mb = _get_meas(pa), _get_meas(pb)
                if ma is None or mb is None:
                    continue
                ha, hb = ma.get("measuredHex"), mb.get("measuredHex")
                de = sm.cie_delta_e(sm.hex_to_srgb(ha), sm.hex_to_srgb(hb)) if (ha and hb) else 0.0
                sa, sb = ma["structure"], mb["structure"]
                struct_diff = bool(sa.get("hasStructure")) != bool(sb.get("hasStructure"))
                aa = sa.get("dominantDirectionDeg") if sa.get("dominantDirectionDeg") is not None else sa.get("orientationDeg")
                ab = sb.get("dominantDirectionDeg") if sb.get("dominantDirectionDeg") is not None else sb.get("orientationDeg")
                if sa.get("hasStructure") and sb.get("hasStructure") and aa is not None and ab is not None:
                    if _orientation_diff_deg(aa, ab) > 22.0:
                        struct_diff = True

                if de >= float(crop_diff_delta_e) or struct_diff:
                    errors.append({
                        "parts": [pa, pb],
                        "cropDeltaE": round(float(de), 2),
                        "structureDiffers": struct_diff,
                        "reason": (
                            f"Duplicate authored stack rejected: parts '{pa}' and '{pb}' look different in the concept "
                            f"(lit crop deltaE={de:.1f}, structureDiffers={struct_diff}) but carry identical layer stacks."
                        ),
                    })
    return errors


def evaluate_authoring_check_gate(
    material_plan: dict[str, dict[str, Any]],
    part_renders: dict[str, dict[str, Any]],
    part_crops: dict[str, str | Path | np.ndarray],
    *,
    crop_paths: dict[str, str] | None = None,
    **check_kwargs: Any,
) -> dict[str, Any]:
    """Run the full per-part concept check + duplicate-stack rejection gate.

    `part_renders[part]` may be `{rgb, mask?, path?}` or an image path / ndarray.
    """
    dup_errors = check_duplicate_stacks(material_plan, part_crops)
    part_results: dict[str, dict[str, Any]] = {}
    failed_parts: list[dict[str, Any]] = []
    accepted_differences: dict[str, str] = {}

    for pname, entry in material_plan.items():
        base = pname.split(":", 1)[0]
        crop_src = part_crops.get(pname)
        if crop_src is None:
            crop_src = part_crops.get(base)
        rend_src = part_renders.get(pname)
        if rend_src is None:
            rend_src = part_renders.get(base)
        if crop_src is None or rend_src is None:
            continue

        rend_mask = None
        rend_path = None
        unlit_base_src = None
        emission_src = None
        emis_strength = None
        if isinstance(rend_src, dict):
            rend_img = rend_src.get("rgb") if rend_src.get("rgb") is not None else rend_src.get("rgbPath")
            rend_path = rend_src.get("rgbPath") or rend_src.get("path")
            unlit_base_src = rend_src.get("unlitBaseRgb") if rend_src.get("unlitBaseRgb") is not None else rend_src.get("unlitBasePath")
            emission_src = rend_src.get("emissionRgb") if rend_src.get("emissionRgb") is not None else rend_src.get("emissionPath")
            emis_strength = rend_src.get("emissiveStrength")
            if rend_src.get("mask") is not None:
                rend_mask = np.asarray(rend_src["mask"], dtype=bool)
            elif rend_src.get("maskPath"):
                rend_mask = _load_rgb_u8(rend_src["maskPath"])[:, :, 0] > 127
        else:
            rend_img = rend_src
            if isinstance(rend_src, (str, Path)):
                rend_path = str(rend_src)

        crop_mask = None
        crop_img = crop_src
        cpath = (crop_paths or {}).get(pname) or (crop_paths or {}).get(base)
        if isinstance(crop_src, dict):
            crop_img = crop_src.get("rgb") if crop_src.get("rgb") is not None else crop_src.get("rgbPath")
            if cpath is None:
                cpath = crop_src.get("rgbPath") or crop_src.get("path")
            if crop_src.get("mask") is not None:
                crop_mask = np.asarray(crop_src["mask"], dtype=bool)
            elif crop_src.get("maskPath"):
                crop_mask = _load_rgb_u8(crop_src["maskPath"])[:, :, 0] > 127
        elif cpath is None and isinstance(crop_src, (str, Path)):
            cpath = str(crop_src)

        res = check_part_against_crop(
            pname,
            rend_img,
            crop_img,
            rendered_mask=rend_mask,
            crop_mask=crop_mask,
            rendered_path=rend_path,
            crop_path=cpath,
            authored_stack=entry,
            unlit_base_rgb=unlit_base_src,
            emission_rgb=emission_src,
            emissive_strength=emis_strength,
            intended_difference=entry.get("intended_difference"),
            **check_kwargs,
        )
        part_results[pname] = res
        if not res["passed"]:
            failed_parts.append(res)
        elif (not res["rawPassed"]) and res.get("intendedDifference"):
            accepted_differences[pname] = res["intendedDifference"]

    passed = (len(dup_errors) == 0) and (len(failed_parts) == 0)
    return {
        "passed": passed,
        "parts": part_results,
        "failedParts": failed_parts,
        "duplicateErrors": dup_errors,
        "acceptedDifferences": accepted_differences,
    }


def run_part_concept_check(
    glb_path: str | Path,
    material_plan: dict[str, dict[str, Any]],
    part_crops: dict[str, str | Path | dict[str, Any]],
    out_dir: str | Path,
    *,
    concept_camera_dir: list[float] | tuple[float, float, float] | None = None,
    cal_res: int = 320,
    timeout: float = 240.0,
) -> dict[str, Any]:
    """Render each part under calibrated neutral light from the concept's direction and check against crops."""
    glb = Path(glb_path).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    opts = {
        "mode": "concept_check",
        "calRes": int(cal_res),
        "savePartRenders": True,
        "materialPlan": material_plan,
        "conceptCameraDir": list(concept_camera_dir) if concept_camera_dir else [0.0, -1.0, 0.0],
    }
    _run_local_blender_script(
        "blender_light_check.py",
        [str(glb), str(out), json.dumps(opts, ensure_ascii=False)],
        cwd=out,
        timeout=timeout,
    )
    rep_path = out / "light_check.json"
    lrep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    part_renders = lrep.get("partRenders") or {}
    c_paths = {
        k: (str(v.get("rgbPath") or v.get("path") or "") if isinstance(v, dict) else str(v))
        for k, v in part_crops.items()
    }
    gate = evaluate_authoring_check_gate(
        material_plan,
        part_renders,
        part_crops,
        crop_paths=c_paths,
    )
    gate["untexturedParts"] = lrep.get("untexturedParts") or []
    if gate["untexturedParts"]:
        gate["passed"] = False
    (out / "authoring_check.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    return gate


# ---------------------------------------------------------------------------
# Texel density & Blender bridge helpers
# ---------------------------------------------------------------------------

def measure_glb_texel_density(glb_path: str | Path) -> dict[str, Any]:
    """Compute achieved texels/metre and texture-set count directly from a delivered GLB."""
    import base64
    import io
    from PIL import Image
    from .draft_views import _matrix
    from .motion_edit import _get_buffer_bytes, _load_glb, _read_accessor

    path = Path(glb_path)
    doc = _load_glb(path)
    gltf = doc.gltf
    images = gltf.get("images") or []
    textures = gltf.get("textures") or []
    materials = gltf.get("materials") or []
    meshes = gltf.get("meshes") or []
    views = gltf.get("bufferViews") or []

    img_sizes: dict[int, tuple[int, int]] = {}
    for idx, im in enumerate(images):
        raw = None
        if "bufferView" in im and int(im["bufferView"]) < len(views):
            bv = views[int(im["bufferView"])]
            buf = _get_buffer_bytes(doc, bv["buffer"])
            off = int(bv.get("byteOffset", 0))
            raw = memoryview(buf)[off : off + int(bv["byteLength"])]
        elif isinstance(im.get("uri"), str) and "," in im["uri"]:
            raw = base64.b64decode(im["uri"].split(",", 1)[1])
        if raw is not None:
            with Image.open(io.BytesIO(raw)) as pil_im:
                img_sizes[idx] = pil_im.size

    def _mat_base_image_idx(mat_idx: int | None) -> int | None:
        if mat_idx is None or mat_idx < 0 or mat_idx >= len(materials):
            return None
        pbr = materials[mat_idx].get("pbrMetallicRoughness") or {}
        bct = pbr.get("baseColorTexture")
        if not isinstance(bct, dict) or "index" not in bct:
            return None
        tidx = int(bct["index"])
        if tidx < 0 or tidx >= len(textures):
            return None
        tex = textures[tidx]
        src = tex.get("source")
        if src is None:
            ext = tex.get("extensions") or {}
            for k in ("EXT_texture_webp", "EXT_texture_avif"):
                if k in ext:
                    src = ext[k].get("source")
                    break
        return int(src) if src is not None else None

    nodes = gltf.get("nodes") or []
    scenes = gltf.get("scenes") or []
    roots = scenes[gltf.get("scene", 0)].get("nodes", []) if scenes else list(range(len(nodes)))
    stack = [(i, np.eye(4, dtype=np.float64)) for i in reversed(roots)]

    total_texel_area = 0.0
    total_world_area = 0.0
    used_base_images: set[int] = set()
    while stack:
        node_idx, parent_m = stack.pop()
        if not (0 <= node_idx < len(nodes)):
            continue
        node = nodes[node_idx]
        wmat = parent_m @ _matrix(node)
        for ch in reversed(node.get("children") or []):
            stack.append((int(ch), wmat))
        m_idx = node.get("mesh")
        if m_idx is None or m_idx >= len(meshes):
            continue
        for prim in meshes[m_idx].get("primitives") or []:
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs or "TEXCOORD_0" not in attrs:
                continue
            im_idx = _mat_base_image_idx(prim.get("material"))
            if im_idx is None or im_idx not in img_sizes:
                continue
            used_base_images.add(im_idx)
            iw, ih = img_sizes[im_idx]
            pos = _read_accessor(doc, attrs["POSITION"]).astype(np.float64)
            uv = _read_accessor(doc, attrs["TEXCOORD_0"]).astype(np.float64)
            if "indices" in prim:
                idx_arr = _read_accessor(doc, prim["indices"]).astype(np.int64).reshape(-1)
            else:
                idx_arr = np.arange(len(pos), dtype=np.int64)
            if len(idx_arr) < 3:
                continue
            tris = idx_arr[: (len(idx_arr) // 3) * 3].reshape(-1, 3)
            wpos = pos @ wmat[:3, :3].T + wmat[:3, 3]
            p3 = wpos[tris]
            u3 = uv[tris]
            a3 = 0.5 * np.linalg.norm(np.cross(p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0]), axis=1)
            e1 = u3[:, 1] - u3[:, 0]
            e2 = u3[:, 2] - u3[:, 0]
            auv = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
            total_world_area += float(a3.sum())
            total_texel_area += float(auv.sum()) * float(iw * ih)

    tpm = math.sqrt(total_texel_area / total_world_area) if (total_world_area > 1e-9 and total_texel_area > 0) else None
    atlas_sizes = [img_sizes[i][0] for i in sorted(used_base_images) if i in img_sizes]
    return {
        "texelsPerMetre": round(tpm, 1) if tpm is not None else None,
        "textureSets": max(1, len(used_base_images)),
        "atlasSizes": atlas_sizes,
        "worldAreaM2": round(total_world_area, 4),
    }


# Windows refuses a command line above 32767 characters, and a part with many materials has a longer recipe.
MAX_ARGS_CHARS = 16_000


def _run_local_blender_script(script_name: str, args: list[str], *, cwd: Path, timeout: float = 360.0,
                              cancel_event=None) -> None:
    """Execute one of our `core_daemon/scripts/*.py` bridges via the discovered Blender binary."""
    import os
    import subprocess
    from .planner import run_subprocess_bounded
    from .production import blender_env, find_blender_executable

    override = os.environ.get("ASSET_STUDIO_BLENDER")
    blender_bin = Path(override) if (override and Path(override).is_file()) else find_blender_executable()
    script_path = SCRIPTS_DIR / script_name
    if not script_path.is_file():
        raise FileNotFoundError(f"Missing material script: {script_path}")
    if script_name == "blender_light_check.py" and len(args) == 3:
        from .bake_backend import render_device
        opts = json.loads(args[2])
        opts["renderDevice"] = render_device(Path(args[0]).stat().st_size,
                                             resolution=int(opts.get("res", 512)), samples=int(opts.get("samples", 24)))
        args = [*args[:2], json.dumps(opts, ensure_ascii=False)]
    if sum(len(a) for a in args) > MAX_ARGS_CHARS:
        args_file = Path(cwd) / f"{script_path.stem}_args.json"
        args_file.write_text(json.dumps([str(script_path), *args], ensure_ascii=False), encoding="utf-8")
        script_path, args = SCRIPTS_DIR / "blender_args_file.py", [str(args_file.resolve())]
    cmd = [
        str(blender_bin),
        "--background",
        "--factory-startup",
        "--python-exit-code", "1",
        "--python", str(script_path),
        "--",
        *args,
    ]
    with tempfile.TemporaryDirectory(dir=cwd, prefix="as-mat-") as scratch:
        rc, out, err, timed_out = run_subprocess_bounded(
            cmd, cwd=cwd, timeout=timeout, cancel_event=cancel_event, env=blender_env(scratch=Path(scratch))
        )
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout)
    if rc != 0:
        tail = (err or out or b"").decode("utf-8", "replace")[-1200:]
        raise RuntimeError(f"{script_name} failed (exit {rc}): {tail}")


def bake_glb_materials_for_delivery(
    in_glb: str | Path,
    out_glb: str | Path,
    *,
    materials: dict[str, Any],
    budget: dict[str, Any] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run Stages 1-4 at full delivery texel density on `in_glb` using explicit authored `materials`."""
    validated = validate_authored_materials(materials)
    in_path = Path(in_glb).resolve()
    out_path = Path(out_glb).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eff_budget = dict(budget or {"texelDensity": 1024, "texMax": 2048})
    eff_timeout = float(timeout) if timeout is not None else (900.0 if int(eff_budget.get("texMax") or 2048) >= 4096 else 360.0)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mat_deliver_", dir=out_path.parent) as td:
        meta_path = Path(td) / "material_meta.json"
        opts = {
            "budget": eff_budget,
            "materials": validated,
            "autoUnwrap": True,
            "aoSamples": 8,
            "thicknessSamples": 4,
            "bevelSamples": 4,
        }
        _run_local_blender_script(
            "blender_material_process.py",
            [str(in_path), str(out_path), str(meta_path), json.dumps(opts, ensure_ascii=False)],
            cwd=Path(td),
            timeout=eff_timeout,
        )
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    sets = meta.get("textureSets") or []
    return {
        "path": str(out_path),
        "atlasSize": sets[0]["atlasSize"] if sets else None,
        "textureSets": len(sets) or 1,
        "bakeSeconds": round(time.monotonic() - t0, 2),
        "materialPlan": meta.get("materialPlan") or {},
        "sets": sets,
    }


def _seam_evidence(audit):
    """Largest per-mesh length-weighted mean across same-material split edges."""
    measured=[]
    for node in audit.get("nodes") or []:
        record=(node.get("surfaceSeams") or {}).get("sameMaterialBaseColorStep8bit")
        if record and record.get("sampledEdges",0)>0:
            measured.append((float(record["mean"]),str(node.get("name") or ""),int(record["sampledEdges"])))
    if measured:
        peak,part,_=max(measured)
        return peak,part,sum(n for _,_,n in measured)
    # Older callers can provide an assembly-wide scalar.
    value=(audit.get("seams") or {}).get("sameMaterialBaseColorStep8bit")
    return (float(value),None,None) if value is not None else (None,None,0)


def run_light_check(
    glb_path: str | Path,
    out_dir: str | Path,
    *,
    material_plan: dict[str, Any] | None = None,
    mode: str = "quick",
    res: int = 512,
    samples: int = 24,
    concept_camera_dir: list[float] | tuple[float, float, float] | None = None,
    concept_projection: dict[str, Any] | None = None,
    max_seam_step_8bit: float = 28.0,
    inspected_surfaces=None,
    cancel_event=None,
    timeout: float = 360.0,
) -> dict[str, Any]:
    """Stage 6: Check under light — render under neutral studio & warm low sun, check untextured parts,
    UV seam continuity, and per-part authored colour CIE Delta E (< 10).
    """
    from .delivery_audit import audit_delivery

    glb = Path(glb_path).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    opts = {
        "mode": mode,
        "res": int(res),
        "samples": int(samples),
        "materialPlan": material_plan or {},
        "conceptCameraDir": list(concept_camera_dir) if concept_camera_dir else None,
        "conceptProjection": concept_projection,
    }
    _run_local_blender_script(
        "blender_light_check.py",
        [str(glb), str(out), json.dumps(opts, ensure_ascii=False)],
        cwd=out,
        timeout=timeout,
        **({"cancel_event": cancel_event} if cancel_event is not None else {}),
    )
    report_path = out / "light_check.json"
    if not report_path.is_file():
        raise RuntimeError(f"Light check did not produce {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    if inspected_surfaces is not None:
        from .delivery_audit import SurfaceAudit
        from .store import file_digest
        if callable(inspected_surfaces):
            inspected_surfaces = inspected_surfaces()
        if not isinstance(inspected_surfaces,SurfaceAudit) or file_digest(glb)!=inspected_surfaces.digest:
            raise ValueError("delivery changed between surface and lighting inspection")
        audit=inspected_surfaces.report
    else:
        audit = audit_delivery(glb)
    seam_step,part,samples=_seam_evidence(audit)
    surf = audit.get("surfaceMaterials") or {}
    invalid_maps = int(surf.get("invalidMapCount") or 0)

    failures = list(report.get("failures") or [])
    if invalid_maps > 0:
        failures.append(f"GLB has {invalid_maps} unreadable material map(s)")
    if seam_step is not None and seam_step > float(max_seam_step_8bit):
        failures.append(
            f"Pattern/colour breaks at UV seam (sameMaterialBaseColorStep8bit={seam_step:.1f} > {max_seam_step_8bit:.1f})"
        )

    report["seamCheck"] = {
        "sameMaterialBaseColorStep8bit": round(seam_step, 2) if seam_step is not None else None,
        "worstPart":part,"sampledEdges":samples,
        "threshold": float(max_seam_step_8bit),
        "passed": seam_step <= float(max_seam_step_8bit) if seam_step is not None else None,
    }
    report["deliveryAudit"] = {
        "triangles": audit.get("triangles"),
        "meshCount": audit.get("meshCount"),
        "invalidMapCount": invalid_maps,
        "texturedAreaPct": surf.get("texturedAreaPct"),
    }
    report["failures"] = failures
    report["passed"] = len(failures) == 0
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def compose_eight_view_sheet(
    title: str,
    concept_path: str | Path | None,
    renders: dict[str, dict[str, str]],
    out_jpg: str | Path,
    *,
    max_width: int = 1280,
    tile_px: int = 240,
) -> Path:
    """Assemble an 8-view dual-light verification sheet (neutral + warm sun) with the concept beside them."""
    from PIL import Image, ImageDraw

    views_order = ("front", "right", "back", "left", "tq_fl", "tq_fr", "tq_br", "tq_bl")
    neutral_map = renders.get("neutral") or {}
    warm_map = renders.get("warm_sun") or {}
    has_concept_cam = bool(neutral_map.get("concept_angle"))

    pad = 8
    header_h = 34
    label_h = 18
    left_w = tile_px * 2 + pad if has_concept_cam else tile_px * 2
    cols = 4
    rows = 4
    grid_w = cols * tile_px + (cols + 1) * pad
    grid_h = rows * (tile_px + label_h) + (rows + 1) * pad
    total_w = left_w + pad + grid_w + pad
    total_h = header_h + grid_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 9), title, fill=(235, 238, 244))

    def _fit_tile(img_path: str | Path, w_t: int, h_t: int) -> Image.Image:
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            im.thumbnail((w_t, h_t), Image.LANCZOS)
            bg = Image.new("RGB", (w_t, h_t), (34, 36, 42))
            ox = (w_t - im.width) // 2
            oy = (h_t - im.height) // 2
            bg.paste(im, (ox, oy))
            return bg

    if concept_path and Path(concept_path).is_file():
        c_h = (grid_h - pad - 2 * label_h) // 2 if has_concept_cam else (grid_h - label_h)
        c_tile = _fit_tile(concept_path, left_w - pad, c_h)
        canvas.paste(c_tile, (pad, header_h + label_h))
        draw.text((pad + 4, header_h + 2), "Concept Reference", fill=(210, 220, 235))
        if has_concept_cam:
            y2 = header_h + label_h + c_h + pad
            ca_tile = _fit_tile(neutral_map["concept_angle"], left_w - pad, c_h)
            canvas.paste(ca_tile, (pad, y2 + label_h))
            draw.text((pad + 4, y2 + 2), "Model (Concept Camera, Neutral)", fill=(160, 220, 255))

    row_specs = [
        ("Neutral", neutral_map, views_order[:4]),
        ("Neutral", neutral_map, views_order[4:]),
        ("WarmSun", warm_map, views_order[:4]),
        ("WarmSun", warm_map, views_order[4:]),
    ]
    x_base = left_w + pad
    for ri, (tag, rmap, vlist) in enumerate(row_specs):
        y0 = header_h + pad + ri * (tile_px + label_h + pad)
        for ci, vname in enumerate(vlist):
            x0 = x_base + pad + ci * (tile_px + pad)
            draw.text((x0 + 2, y0), f"{tag} · {vname}", fill=(200, 206, 218))
            vp = rmap.get(vname)
            if vp and Path(vp).is_file():
                tile = _fit_tile(vp, tile_px, tile_px)
                canvas.paste(tile, (x0, y0 + label_h))

    if canvas.width > max_width:
        nh = int(round(canvas.height * (max_width / canvas.width)))
        canvas = canvas.resize((max_width, nh), Image.LANCZOS)

    out_p = Path(out_jpg)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, format="JPEG", quality=88, optimize=True)
    return out_p
