"""Standard Material Process — Stage 3 (Explicit Authored Layer Vocabulary) and Stage 4 (UV Map Generation).

Paired with `core_daemon/data/materials.json` (layer-type & mask-source vocabulary ONLY — zero
ready-made material stacks). Every part's material is authored explicitly as a stack of typed
layers with explicit numeric/hex parameters and explicit masks. Missing parameters or missing
parts raise explicit errors rather than falling back to defaults.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any

try:
    import bpy
except ImportError:  # pragma: no cover - standalone / unit test mode
    bpy = None

import numpy as np


class MissingAuthoredMaterialsError(ValueError):
    """Raised when one or more mesh parts lack an explicit authored material stack."""

    def __init__(self, missing_parts: list[str]):
        self.missing_parts = sorted(set(missing_parts))
        super().__init__(
            "Texturing stopped: missing authored material stack for part(s): "
            + ", ".join(self.missing_parts)
            + ". Author an explicit layer stack for every part (there is no grey fallback or automatic assignment)."
        )


# ---------------------------------------------------------------------------
# Vocabulary loading & strict authoring validation (NO ready-made stacks!)
# ---------------------------------------------------------------------------

def default_vocabulary_path() -> Path:
    """Locate `core_daemon/data/materials.json` whether imported from repo or copied into a scratch dir."""
    env_p = os.environ.get("ASSET_STUDIO_MATERIALS_JSON")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    here = Path(__file__).resolve()
    for cand in (
        here.parent.parent / "data" / "materials.json",
        here.parent / "materials.json",
        Path.cwd() / "core_daemon" / "data" / "materials.json",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not locate core_daemon/data/materials.json")


_VOCAB_CACHE: dict[str, Any] | None = None


def load_vocabulary(path: str | Path | None = None, *, reload: bool = False) -> dict[str, Any]:
    """Load and cache the layer-type and mask-source vocabulary schema."""
    global _VOCAB_CACHE
    if path is None and _VOCAB_CACHE is not None and not reload:
        return _VOCAB_CACHE
    p = Path(path) if path is not None else default_vocabulary_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    if "stacks" in data:
        raise RuntimeError("Product materials.json must contain only layer/mask vocabulary, not ready-made stacks")
    if path is None:
        _VOCAB_CACHE = data
    return data


def list_layer_types() -> list[str]:
    return sorted(load_vocabulary().get("layer_types", {}).keys())


def list_mask_sources() -> list[str]:
    return sorted(load_vocabulary().get("mask_sources", {}).keys())


# ---------------------------------------------------------------------------
# Exact sRGB <-> Linear RGB & CIE Lab / Delta E colour math
# ---------------------------------------------------------------------------

def hex_to_srgb(hex_color: str) -> np.ndarray:
    """Parse '#rrggbb' or 'rrggbb' into float32 sRGB [0, 1]^3."""
    if not isinstance(hex_color, str):
        raise ValueError(f"Expected hex colour string '#rrggbb', got {type(hex_color).__name__}")
    s = hex_color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        raise ValueError(f"Invalid hex colour: {hex_color!r}")
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32) / np.float32(255.0)


def srgb_to_hex(srgb: np.ndarray | list[float] | tuple[float, ...]) -> str:
    """Convert sRGB [0, 1]^3 to lowercase '#rrggbb'."""
    c = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    r, g, b = (int(round(float(x) * 255.0)) for x in c[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB -> linear RGB transfer."""
    c = np.clip(np.asarray(srgb, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 linear RGB -> sRGB transfer."""
    c = np.clip(np.asarray(lin, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-8), 1.0 / 2.4) - 0.055).astype(np.float32)


def linear_rgb_to_lab(lin: np.ndarray) -> np.ndarray:
    """Convert linear sRGB (..., 3) to CIE L*a*b* (D65 white point)."""
    c = np.clip(np.asarray(lin, dtype=np.float32), 0.0, 1.0)
    x = c[..., 0] * 0.4124564 + c[..., 1] * 0.3575761 + c[..., 2] * 0.1804375
    y = c[..., 0] * 0.2126729 + c[..., 1] * 0.7151522 + c[..., 2] * 0.0721750
    z = c[..., 0] * 0.0193339 + c[..., 1] * 0.1191920 + c[..., 2] * 0.9503041
    xn, yn, zn = 0.95047, 1.00000, 1.08883

    def _f(t):
        d = np.float32(6.0 / 29.0)
        return np.where(t > d ** 3, np.cbrt(np.maximum(t, 0.0)), t / (3.0 * d * d) + 4.0 / 29.0)

    fx, fy, fz = _f(x / xn), _f(y / yn), _f(z / zn)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def srgb_to_lab(srgb: np.ndarray) -> np.ndarray:
    return linear_rgb_to_lab(srgb_to_linear(srgb))


def cie_delta_e(srgb_a: np.ndarray, srgb_b: np.ndarray) -> float:
    """CIE76 Delta E between two sRGB [0, 1]^3 colours."""
    la = srgb_to_lab(np.asarray(srgb_a, dtype=np.float32))
    lb = srgb_to_lab(np.asarray(srgb_b, dtype=np.float32))
    return float(np.linalg.norm(la - lb))


# ---------------------------------------------------------------------------
# Strict Validation of Authored Masks, Layers, and Plans (Zero Silent Defaults)
# ---------------------------------------------------------------------------

_FORBIDDEN_PICK_KEYS = ("stack", "material", "preset", "library", "material_name")

DIRECTIONAL_LAYER_TYPES = frozenset(
    {"brush", "grain", "planks", "weave", "stripes", "trim", "masonry", "painted_surface"}
)
DIRECTIONAL_PATTERN_LAYER_TYPES = frozenset({"planks", "stripes", "masonry", "trim", "weave"})
SECONDARY_DIRECTIONAL_LAYER_TYPES = frozenset({"grain", "brush"})

_DIRECTION_ALIASES = {
    "up": "along_up",
    "along_up": "along_up",
    "vertical": "along_up",
    "along_vertical": "along_up",
    "z": "along_up",
    "along_z": "along_up",
    "horizontal": "along_horizontal",
    "along_horizontal": "along_horizontal",
    "width": "along_horizontal",
    "along_width": "along_horizontal",
    "right": "along_horizontal",
    "along_right": "along_horizontal",
    "x": "along_horizontal",
    "along_x": "along_horizontal",
    "depth": "along_depth",
    "along_depth": "along_depth",
    "forward": "along_depth",
    "along_forward": "along_depth",
    "y": "along_depth",
    "along_y": "along_depth",
    "long_axis": "along_long_axis",
    "along_long_axis": "along_long_axis",
    "short_axis": "along_short_axis",
    "along_short_axis": "along_short_axis",
}


def validate_direction_spec(val: Any, ctx: str) -> str | float | list[float]:
    """Validate an explicit direction in the part's own frame.

    Accepts:
      - Named frame directions: 'along_up' ('along up'/'vertical'/'z'),
        'along_horizontal' ('horizontal'/'x'), 'along_depth' ('depth'/'y'),
        'along_long_axis' ('along the long axis'), 'along_short_axis'.
      - Angle in degrees (float/int or '<deg>deg'/'<deg>°') in the part's front plane
        (0 = horizontal, 90 = vertical, matching crop dominantDirectionDeg).
      - Explicit non-zero 3D vector [dx, dy, dz] in the part's frame.
    """
    if isinstance(val, bool) or val is None:
        raise ValueError(
            f"{ctx}.direction: explicit direction required (e.g. 'along_up', 'along_horizontal', "
            "'along_long_axis', an angle in degrees, or a 3D vector [x, y, z])"
        )
    if isinstance(val, (int, float)):
        fv = float(val)
        if not math.isfinite(fv) or not (-360.0 <= fv <= 360.0):
            raise ValueError(f"{ctx}.direction: angle {fv} must be finite in [-360, 360] degrees")
        return round(fv % 180.0, 4)
    if isinstance(val, str):
        raw = val.strip()
        if not raw:
            raise ValueError(f"{ctx}.direction: direction cannot be empty")
        m_ang = re.fullmatch(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:deg|degrees|°)?", raw, flags=re.I)
        if m_ang:
            fv = float(m_ang.group(1))
            if not math.isfinite(fv) or not (-360.0 <= fv <= 360.0):
                raise ValueError(f"{ctx}.direction: angle {fv} out of range [-360, 360]")
            return round(fv % 180.0, 4)
        norm = re.sub(r"[\s\-]+", "_", raw.lower())
        norm = re.sub(r"^along_the_", "along_", norm)
        if norm in _DIRECTION_ALIASES:
            return _DIRECTION_ALIASES[norm]
        raise ValueError(
            f"{ctx}.direction: unknown direction {val!r}; expected one of "
            "'along_up', 'along_horizontal', 'along_depth', 'along_long_axis', 'along_short_axis', "
            "an angle in degrees (e.g. 90 or 118.2), or a 3D vector [dx, dy, dz]"
        )
    if isinstance(val, (list, tuple)) and len(val) == 3:
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in val):
            raise ValueError(f"{ctx}.direction: 3D direction vector elements must be numbers")
        vec = [float(x) for x in val]
        nrm = math.sqrt(sum(x * x for x in vec))
        if not math.isfinite(nrm) or nrm < 1e-6:
            raise ValueError(f"{ctx}.direction: 3D direction vector cannot be zero")
        return [round(x / nrm, 6) for x in vec]
    raise ValueError(
        f"{ctx}.direction: invalid direction {val!r}; expected named direction, angle in degrees, or [dx, dy, dz]"
    )


def resolve_direction_basis(direction: str | float | list[float], axis_info: dict[str, Any]) -> np.ndarray:
    """Resolve an explicit validated `direction` into a right-handed orthonormal (3, 3) basis.

    Rows are `(e_dir, e_perp, e_normal)`:
      - `e_dir`: unit vector along which planks, stripes, grain, brush strokes, brick courses,
        or `painted_surface` image-UP run.
      - `e_perp`: unit vector across the pattern in the part's front plane (image-RIGHT for `painted_surface`).
      - `e_normal`: unit depth vector orthogonal to `(e_dir, e_perp)`.

    Uses the part's canonical frame (`frame_axes` = [X, Y, Z]) rather than arbitrary principal axes,
    except when `'along_long_axis'` or `'along_short_axis'` is explicitly requested.
    """
    frame = np.asarray(
        axis_info.get("frame_axes") or [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    fx, fy, fz = frame[0], frame[1], frame[2]
    p_axes = np.asarray(
        axis_info.get("axes") or [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    if isinstance(direction, (int, float)):
        rad = math.radians(float(direction))
        # Image (x right, y down) angle `deg` -> 3D front plane (fx right, -fz down)
        e_dir = math.cos(rad) * fx - math.sin(rad) * fz
        # Canonicalize into upper half-plane (z > 0, or x >= 0 when horizontal) so 90 deg is strictly UP
        dz = float(e_dir @ fz)
        dx = float(e_dir @ fx)
        if dz < -1e-6 or (abs(dz) <= 1e-6 and dx < 0.0):
            e_dir = -e_dir
    elif isinstance(direction, (list, tuple)):
        e_dir = np.asarray(direction, dtype=np.float64)
    else:
        key = str(direction).strip().lower()
        if key == "along_up":
            e_dir = fz.copy()
        elif key == "along_horizontal":
            e_dir = fx.copy()
        elif key == "along_depth":
            e_dir = fy.copy()
        elif key == "along_long_axis":
            e_dir = p_axes[0].copy()
        elif key == "along_short_axis":
            e_dir = p_axes[2].copy()
        else:
            e_dir = fz.copy()

    e_dir = e_dir / max(float(np.linalg.norm(e_dir)), 1e-9)
    ref_n = fy if abs(float(e_dir @ fy)) < 0.9 else fz
    e_normal = ref_n - float(ref_n @ e_dir) * e_dir
    e_normal = e_normal / max(float(np.linalg.norm(e_normal)), 1e-9)
    e_perp = np.cross(e_normal, e_dir)
    e_perp = e_perp / max(float(np.linalg.norm(e_perp)), 1e-9)
    return np.stack([e_dir, e_perp, e_normal], axis=0).astype(np.float32)


def stack_has_directional_layer(entry: dict[str, Any] | None) -> bool:
    """Return True if an authored stack explicitly declares a unidirectional pattern layer.

    `planks`, `stripes`, `masonry`, `trim`, and `weave` always count; `grain` and `brush`
    count when applied with meaningful opacity (>= 0.30). `painted_surface` does NOT
    unconditionally force direction checking on isotropic/grid-like crops (its direction is
    checked whenever the crop itself exceeds the direction confidence/anisotropy budgets).
    """
    if not isinstance(entry, dict):
        return False
    for lyr in entry.get("layers") or []:
        if not isinstance(lyr, dict):
            continue
        ltype = str(lyr.get("type", "")).strip().lower()
        op = float(lyr.get("opacity", 1.0))
        if ltype in DIRECTIONAL_PATTERN_LAYER_TYPES and op > 0.05:
            return True
        if ltype in SECONDARY_DIRECTIONAL_LAYER_TYPES and op >= 0.30:
            return True
    return False


def is_emissive_part_stack(entry: dict[str, Any] | None) -> bool:
    """Return True when an authored stack defines an emissive part whose lit render can clip to white.

    Use the declared flux, coverage and optical properties only.
    """
    if not isinstance(entry, dict):
        return False
    active_em: list[tuple[dict[str, Any], float]] = []
    has_transmission = False
    for lyr in entry.get("layers") or []:
        if not isinstance(lyr, dict):
            continue
        ltype = str(lyr.get("type", "")).strip().lower()
        op = float(lyr.get("opacity", 1.0))
        if ltype == "transmission" and op > 0.05 and float(lyr.get("transmission", 0.0)) > 0.1:
            has_transmission = True
        elif ltype == "emission":
            st = float(lyr.get("strength", 0.0))
            if op > 1e-4 and st > 1e-4:
                active_em.append((lyr, op * st))
    if not active_em:
        return False
    total_power = 0.0
    for lyr, pwr in active_em:
        mask = lyr.get("mask") or {}
        if isinstance(mask, dict) and str(mask.get("source", "")).strip().lower() == "all":
            return True
        total_power += pwr
    if has_transmission:
        return False
    return total_power >= 2.0


def measure_emissive_part_color(
    authored_stack: dict[str, Any] | None = None,
    *,
    unlit_base_rgb: np.ndarray | None = None,
    emission_rgb: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    emissive_strength: float | None = None,
) -> dict[str, Any] | None:
    """Measure an emissive part's unclipped colour from its emission colour and unlit base.

    Never relies on a lit render that clips high-strength emission to pure white.
    Uses unlit base + unclipped emission maps when supplied, or derives them directly from
    the authored layer stack.
    """
    base_lin: np.ndarray | None = None
    emis_lin: np.ndarray | None = None
    eff_s: float = float(emissive_strength) if emissive_strength is not None else 0.0
    emit_cov: float = 1.0

    # 1. Sample unlit base & unclipped emission maps when provided
    if unlit_base_rgb is not None:
        ub = np.asarray(unlit_base_rgb, dtype=np.uint8)[:, :, :3]
        h, w = ub.shape[:2]
        m = np.ones((h, w), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if m.shape == (h, w) and m.any():
            hx_b = robust_lit_color_from_region(ub, m, border_erode_px=1 if min(h, w) >= 16 else 0)
            if hx_b:
                base_lin = srgb_to_linear(hex_to_srgb(hx_b))

    if emission_rgb is not None:
        em = np.asarray(emission_rgb, dtype=np.uint8)[:, :, :3]
        h, w = em.shape[:2]
        m = np.ones((h, w), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if m.shape == (h, w) and m.any():
            em_px = em[m].astype(np.float32) / np.float32(255.0)
            max_ch = em_px.max(axis=-1)
            emitting = max_ch > 0.02
            if emitting.any():
                emit_cov = float(emitting.mean())
                sel_lin = srgb_to_linear(em_px[emitting])
                emis_lin = np.median(sel_lin, axis=0).astype(np.float32)

    # 2. Fill missing unlit base / emission / strength directly from authored_stack
    if isinstance(authored_stack, dict):
        layers = [lyr for lyr in (authored_stack.get("layers") or []) if isinstance(lyr, dict)]
        if eff_s <= 1e-4 or emis_lin is None:
            e_acc = np.zeros(3, dtype=np.float32)
            w_sum = 0.0
            for lyr in layers:
                if str(lyr.get("type", "")).strip().lower() != "emission":
                    continue
                op = float(lyr.get("opacity", 1.0))
                st = float(lyr.get("strength", 0.0))
                if op <= 1e-4 or st <= 1e-4 or not lyr.get("color"):
                    continue
                msrc = str((lyr.get("mask") or {}).get("source", "")).strip().lower()
                area_w = 1.0 if msrc == "all" else 0.25
                wt = op * st * area_w
                e_acc += srgb_to_linear(hex_to_srgb(lyr["color"])) * np.float32(wt)
                w_sum += wt
            if w_sum > 1e-6:
                if emis_lin is None:
                    emis_lin = np.clip(e_acc / np.float32(w_sum), 0.0, 1.0)
                if eff_s <= 1e-4:
                    eff_s = w_sum

        if base_lin is None:
            b_acc = np.zeros(3, dtype=np.float32)
            has_base = False
            for lyr in layers:
                ltype = str(lyr.get("type", "")).strip().lower()
                if ltype == "emission":
                    continue
                op = float(lyr.get("opacity", 1.0))
                if op <= 1e-4:
                    continue
                msrc = str((lyr.get("mask") or {}).get("source", "")).strip().lower()
                # Skip localized wear/dirt edge/cavity overlays when estimating bulk unlit body colour
                if msrc not in ("all", ""):
                    continue
                col_lin = None
                if ltype == "painted_surface" and lyr.get("image_path"):
                    p = Path(str(lyr["image_path"]))
                    if p.is_file():
                        try:
                            from PIL import Image

                            with Image.open(p) as im:
                                arr_p = np.asarray(im.convert("RGB"), dtype=np.uint8)
                            hx_p = robust_lit_color_from_region(arr_p, np.ones(arr_p.shape[:2], dtype=bool), border_erode_px=1)
                            if hx_p:
                                col_lin = srgb_to_linear(hex_to_srgb(hx_p))
                        except Exception:
                            col_lin = None
                elif lyr.get("color"):
                    c0 = srgb_to_linear(hex_to_srgb(lyr["color"]))
                    if lyr.get("secondary_color") and ltype in ("stripes", "masonry"):
                        c1 = srgb_to_linear(hex_to_srgb(lyr["secondary_color"]))
                        duty = float(lyr.get("duty", 0.5)) if ltype == "stripes" else 0.5
                        col_lin = np.clip(c0 * duty + c1 * (1.0 - duty), 0.0, 1.0)
                    else:
                        col_lin = c0
                if col_lin is None:
                    continue
                blend = str(lyr.get("blend", "normal")).lower()
                if not has_base and blend == "normal":
                    b_acc = col_lin * np.float32(op)
                    has_base = True
                else:
                    b_acc = _blend_linear_rgb(b_acc[None, :], col_lin[None, :], np.array([op], dtype=np.float32), blend)[0]
                    has_base = True
            if has_base:
                base_lin = np.clip(b_acc, 0.0, 1.0)

    if emis_lin is None and base_lin is None:
        return None
    if eff_s <= 1e-4:
        eff_s = 1.0

    if emis_lin is not None and base_lin is not None:
        w_e = float(np.clip((eff_s * emit_cov) / (1.0 + eff_s * emit_cov), 0.0, 1.0))
        comb_lin = np.clip((1.0 - w_e) * base_lin + w_e * emis_lin, 0.0, 1.0)
    elif emis_lin is not None:
        comb_lin = np.clip(emis_lin, 0.0, 1.0)
    else:
        comb_lin = np.clip(base_lin, 0.0, 1.0)

    comb_hex = srgb_to_hex(linear_to_srgb(comb_lin))
    emis_hex = srgb_to_hex(linear_to_srgb(emis_lin)) if emis_lin is not None else None
    base_hex = srgb_to_hex(linear_to_srgb(base_lin)) if base_lin is not None else None
    src_tag = (
        "emission_and_unlit_base_maps"
        if (emission_rgb is not None or unlit_base_rgb is not None)
        else "emission_and_unlit_base_stack"
    )
    return {
        "measuredHex": comb_hex,
        "dominantPalette": [comb_hex],
        "emissionHex": emis_hex,
        "unlitBaseHex": base_hex,
        "emissiveStrength": round(float(eff_s), 3),
        "source": src_tag,
    }


def _validate_param_value(name: str, val: Any, spec: dict[str, Any], ctx: str) -> Any:
    kind = spec["kind"]
    if kind == "hex":
        return srgb_to_hex(hex_to_srgb(val))
    if kind == "float":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{ctx}.{name}: expected number, got {type(val).__name__}")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{ctx}.{name}: must be finite")
        lo, hi = float(spec["min"]), float(spec["max"])
        if not (lo <= fv <= hi):
            raise ValueError(f"{ctx}.{name}: value {fv} out of range [{lo}, {hi}]")
        return fv
    if kind == "int":
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{ctx}.{name}: expected integer, got {type(val).__name__}")
        lo, hi = int(spec["min"]), int(spec["max"])
        if not (lo <= val <= hi):
            raise ValueError(f"{ctx}.{name}: value {val} out of range [{lo}, {hi}]")
        return int(val)
    if kind == "bool":
        if not isinstance(val, bool):
            raise ValueError(f"{ctx}.{name}: expected boolean, got {type(val).__name__}")
        return val
    if kind == "enum":
        allowed = spec.get("values") or []
        if not isinstance(val, str) or val not in allowed:
            raise ValueError(f"{ctx}.{name}: expected one of {allowed}, got {val!r}")
        return val
    if kind == "range2":
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            raise ValueError(f"{ctx}.{name}: expected [lo, hi] pair")
        lo_b, hi_b = float(spec["min"]), float(spec["max"])
        a, b = float(val[0]), float(val[1])
        if not (lo_b <= a <= hi_b and lo_b <= b <= hi_b and a < b):
            raise ValueError(f"{ctx}.{name}: expected ordered range within [{lo_b}, {hi_b}], got {val!r}")
        return [a, b]
    if kind == "vec3":
        if not isinstance(val, (list, tuple)) or len(val) != 3:
            raise ValueError(f"{ctx}.{name}: expected 3-element vector [x, y, z]")
        vec = [float(x) for x in val]
        if sum(x * x for x in vec) < 1e-10:
            raise ValueError(f"{ctx}.{name}: vector cannot be zero")
        return vec
    if kind == "str":
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{ctx}.{name}: expected non-empty string")
        return val.strip()
    if kind == "path":
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{ctx}.{name}: expected non-empty image path")
        return val.strip()
    if kind == "str_list":
        items = [val] if isinstance(val, str) else val
        if not isinstance(items, list) or not items or not all(isinstance(s, str) and s.strip() for s in items):
            raise ValueError(f"{ctx}.{name}: expected non-empty list of strings")
        return [s.strip() for s in items]
    if kind == "direction":
        return validate_direction_spec(val, ctx)
    raise ValueError(f"{ctx}.{name}: unknown parameter kind {kind!r}")


def validate_mask_spec(mask_spec: Any, *, context: str = "mask") -> dict[str, Any]:
    """Strictly validate a declarative mask tree against the vocabulary (no silent defaults)."""
    if not isinstance(mask_spec, dict) or not mask_spec:
        raise ValueError(f"{context}: mask must be a non-empty object")
    vocab = load_vocabulary()
    mask_ops = vocab.get("mask_ops", {})
    mask_sources = vocab.get("mask_sources", {})

    if "op" in mask_spec:
        op = str(mask_spec["op"]).strip().lower()
        if op not in mask_ops:
            raise ValueError(f"{context}: unknown mask op {op!r}; allowed: {sorted(mask_ops)}")
        out: dict[str, Any] = {"op": op}
        for req in mask_ops[op]["required"]:
            if req not in mask_spec:
                raise ValueError(f"{context}: mask op {op!r} missing required parameter {req!r}")
        if op in ("and", "or"):
            subs = mask_spec["masks"]
            if not isinstance(subs, list) or len(subs) < 2:
                raise ValueError(f"{context}: mask op {op!r} requires a list of at least 2 child masks")
            out["masks"] = [validate_mask_spec(m, context=f"{context}.{op}[{i}]") for i, m in enumerate(subs)]
        elif op == "invert":
            out["mask"] = validate_mask_spec(mask_spec["mask"], context=f"{context}.invert")
        elif op == "subtract":
            out["a"] = validate_mask_spec(mask_spec["a"], context=f"{context}.subtract.a")
            out["b"] = validate_mask_spec(mask_spec["b"], context=f"{context}.subtract.b")
        elif op == "remap":
            out["mask"] = validate_mask_spec(mask_spec["mask"], context=f"{context}.remap")
            for k in ("in_low", "in_high", "out_low", "out_high"):
                v = mask_spec[k]
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"{context}.remap.{k}: expected number")
                out[k] = float(v)
        elif op == "smoothstep":
            out["mask"] = validate_mask_spec(mask_spec["mask"], context=f"{context}.smoothstep")
            for k in ("low", "high"):
                v = mask_spec[k]
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"{context}.smoothstep.{k}: expected number")
                out[k] = float(v)
        return out

    if "source" not in mask_spec:
        raise ValueError(f"{context}: mask must specify 'source' or 'op'")
    src = str(mask_spec["source"]).strip().lower()
    if src not in mask_sources:
        raise ValueError(f"{context}: unknown mask source {src!r}; allowed: {sorted(mask_sources)}")

    sdef = mask_sources[src]
    req_params = sdef.get("params", {})
    opt_params = sdef.get("optional", {})
    allowed_keys = {"source", "invert"} | set(req_params.keys()) | set(opt_params.keys())
    extra = set(mask_spec.keys()) - allowed_keys
    if extra:
        raise ValueError(f"{context}: unknown parameter(s) {sorted(extra)} for mask source {src!r}")

    out = {"source": src}
    for pname, pspec in req_params.items():
        if pname not in mask_spec:
            raise ValueError(f"{context}: mask source {src!r} missing required parameter {pname!r}")
        out[pname] = _validate_param_value(pname, mask_spec[pname], pspec, f"{context}({src})")
    for pname, pspec in opt_params.items():
        if pname in mask_spec:
            out[pname] = _validate_param_value(pname, mask_spec[pname], pspec, f"{context}({src})")
    if "invert" in mask_spec:
        if not isinstance(mask_spec["invert"], bool):
            raise ValueError(f"{context}.invert: expected boolean")
        out["invert"] = mask_spec["invert"]

    if src == "part_id" and "parts" not in out and "id" not in out:
        raise ValueError(f"{context}(part_id): must specify 'parts' or 'id'")
    if src == "edge_band" and "band" not in out and "from_edge" not in out:
        raise ValueError(f"{context}(edge_band): must specify 'band' or 'from_edge'")
    return out


def validate_authored_layer(layer: Any, *, part_name: str, layer_index: int) -> dict[str, Any]:
    """Strictly validate one authored layer. Every required parameter must be explicitly supplied."""
    ctx = f"part '{part_name}' layer[{layer_index}]"
    if not isinstance(layer, dict):
        raise ValueError(f"{ctx}: layer must be an object")
    for bad in _FORBIDDEN_PICK_KEYS:
        if bad in layer:
            raise ValueError(f"{ctx}: selection by name ({bad!r}) is not supported; author explicit layer parameters")

    vocab = load_vocabulary()
    layer_types = vocab["layer_types"]
    blend_modes = vocab["blend_modes"]

    if "type" not in layer:
        raise ValueError(f"{ctx}: missing required parameter 'type'")
    ltype = str(layer["type"]).strip().lower()
    if ltype not in layer_types:
        raise ValueError(f"{ctx}: unknown layer type {ltype!r}; allowed: {sorted(layer_types)}")

    if "mask" not in layer:
        raise ValueError(f"{ctx}({ltype}): missing required parameter 'mask'")
    if "opacity" not in layer:
        raise ValueError(f"{ctx}({ltype}): missing required parameter 'opacity'")
    if "blend" not in layer:
        raise ValueError(f"{ctx}({ltype}): missing required parameter 'blend'")

    out: dict[str, Any] = {
        "type": ltype,
        "mask": validate_mask_spec(layer["mask"], context=f"{ctx}({ltype}).mask"),
        "opacity": _validate_param_value(
            "opacity", layer["opacity"], {"kind": "float", "min": 0.0, "max": 1.0}, f"{ctx}({ltype})"
        ),
        "blend": _validate_param_value(
            "blend", layer["blend"], {"kind": "enum", "values": blend_modes}, f"{ctx}({ltype})"
        ),
    }

    pdefs = layer_types[ltype]["params"]
    allowed_keys = {"type", "mask", "opacity", "blend", "name"} | set(pdefs.keys())
    unknown = set(layer.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"{ctx}({ltype}): unknown parameter(s) {sorted(unknown)}")

    if "name" in layer:
        if not isinstance(layer["name"], str):
            raise ValueError(f"{ctx}({ltype}).name: expected string")
        out["name"] = layer["name"]

    for pname, pspec in pdefs.items():
        if pname not in layer:
            raise ValueError(f"{ctx}({ltype}): missing required parameter {pname!r}")
        out[pname] = _validate_param_value(pname, layer[pname], pspec, f"{ctx}({ltype})")

    if ltype == "painted_surface" and out["roughness_min"] > out["roughness_max"]:
        raise ValueError(
            f"{ctx}(painted_surface): roughness_min ({out['roughness_min']}) > roughness_max ({out['roughness_max']})"
        )
    return out


def validate_authored_part(part_name: str, entry: Any) -> dict[str, Any]:
    """Strictly validate one part's authored material stack (rejects stack-by-name & missing params)."""
    if not isinstance(entry, dict):
        raise ValueError(f"Part '{part_name}': material specification must be an object with 'layers'")
    for bad in _FORBIDDEN_PICK_KEYS:
        if bad in entry:
            raise ValueError(
                f"Part '{part_name}': material selection by name ({bad!r}) is not allowed; "
                "author an explicit 'layers' stack from the layer vocabulary."
            )
    allowed_part_keys = {"layers", "tags", "intended_difference", "notes", "seed"}
    unknown = set(entry.keys()) - allowed_part_keys
    if unknown:
        raise ValueError(f"Part '{part_name}': unknown field(s) {sorted(unknown)} in authored material")
    layers = entry.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError(f"Part '{part_name}': must author a non-empty 'layers' list")

    cleaned_layers = [
        validate_authored_layer(lyr, part_name=part_name, layer_index=i)
        for i, lyr in enumerate(layers)
    ]
    tags: list[str] = []
    if "tags" in entry and entry["tags"] is not None:
        if not isinstance(entry["tags"], list) or not all(isinstance(t, str) and t.strip() for t in entry["tags"]):
            raise ValueError(f"Part '{part_name}': 'tags' must be a list of non-empty strings")
        tags = sorted({t.strip().lower() for t in entry["tags"]})
    out: dict[str, Any] = {
        "layers": cleaned_layers,
        "tags": tags,
    }
    if "seed" in entry:
        if type(entry["seed"]) is not int or not 0 <= entry["seed"] <= 1_000_000:
            raise ValueError(f"Part '{part_name}': seed must be an integer in [0,1000000]")
        out["seed"] = entry["seed"]
    if entry.get("intended_difference") is not None:
        diff_txt = str(entry["intended_difference"]).strip()
        if diff_txt:
            out["intended_difference"] = diff_txt
    if entry.get("notes") is not None:
        out["notes"] = str(entry["notes"]).strip()
    return out


def validate_authored_plan(
    plan: Any,
    *,
    required_parts: list[str] | set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate an entire per-part authored material plan.

    Raises `MissingAuthoredMaterialsError` if any required part has no authored material,
    and `ValueError` for any missing parameter, out-of-range value, or stack-by-name attempt.
    """
    if plan is None:
        if required_parts:
            raise MissingAuthoredMaterialsError(list(required_parts))
        raise ValueError("Material plan must be a non-empty object keyed by part name")
    if not isinstance(plan, dict) or not plan:
        if required_parts:
            raise MissingAuthoredMaterialsError(list(required_parts))
        raise ValueError("Material plan must be a non-empty object keyed by part name")
    if "*" in plan:
        raise ValueError("Wildcard '*' material assignment is not allowed; author each part explicitly")

    cleaned: dict[str, dict[str, Any]] = {}
    for pname, entry in plan.items():
        if not isinstance(pname, str) or not pname.strip():
            raise ValueError("Material plan keys must be non-empty part names")
        cleaned[pname] = validate_authored_part(pname, entry)

    if required_parts is not None:
        missing = []
        for req in required_parts:
            base = req.split(":", 1)[0]
            if req not in cleaned and base not in cleaned:
                missing.append(req)
        if missing:
            raise MissingAuthoredMaterialsError(missing)
    return cleaned


def layer_stack_fingerprint(entry: dict[str, Any]) -> str:
    """Canonical fingerprint of a part's authored layer stack (used to reject identical stacks on different parts)."""
    layers = []
    for lyr in entry.get("layers", []):
        norm = {k: v for k, v in lyr.items() if k != "name"}
        layers.append(norm)
    blob = json.dumps([entry.get("seed", 0), layers], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _collect_proximity(mask: dict[str, Any], out: set[str], tags: set[str]) -> None:
    if not isinstance(mask, dict):
        return
    if "op" in mask:
        for k in ("masks",):
            for sub in mask.get(k) or []:
                _collect_proximity(sub, out, tags)
        for k in ("mask", "a", "b"):
            if isinstance(mask.get(k), dict):
                _collect_proximity(mask[k], out, tags)
        return
    if str(mask.get("source", "")).lower() == "near_material":
        tags.add(str(mask["tag"]).lower())
    if str(mask.get("source", "")).lower() == "near_part":
        pts = mask.get("parts") or []
        if isinstance(pts, str):
            pts = [pts]
        for p in pts:
            out.add(str(p).strip())


def collect_plan_proximity_requirements(
    plan: dict[str, dict[str, Any]],
) -> tuple[dict[str, set[str]], set[str]]:
    """Scan an authored plan to discover which part tags and `near_part` targets Stage 2 must compute."""
    part_tags: dict[str, set[str]] = {}
    near_parts: set[str] = set()
    requested_tags: set[str] = set()
    for pname, entry in plan.items():
        base = pname.split(":", 1)[0]
        tags = {str(tag).lower() for tag in entry.get("tags") or []}
        if tags:
            part_tags.setdefault(base, set()).update(tags)
        for lyr in entry.get("layers") or []:
            _collect_proximity(lyr.get("mask") or {}, near_parts, requested_tags)
    return {name: used for name, tags in part_tags.items() if (used := tags & requested_tags)}, near_parts


# ---------------------------------------------------------------------------
# Deterministic 3D procedural math (value noise, fBm, Voronoi cells)
# ---------------------------------------------------------------------------

def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    if abs(edge1 - edge0) < 1e-6:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - np.float32(edge0)) / np.float32(edge1 - edge0), 0.0, 1.0)
    return (t * t * (np.float32(3.0) - np.float32(2.0) * t)).astype(np.float32)


def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic uint32 spatial hash mapped to [0, 1) float32."""
    h = (
        ix.astype(np.uint32) * np.uint32(374761393)
        ^ iy.astype(np.uint32) * np.uint32(668265263)
        ^ iz.astype(np.uint32) * np.uint32(2147483647)
        ^ np.uint32((int(seed) * 1597334677) & 0xFFFFFFFF)
    )
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = h ^ (h >> np.uint32(16))
    return (h & np.uint32(0xFFFFFF)).astype(np.float32) / np.float32(16777216.0)


def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int = 0) -> np.ndarray:
    h = (
        ix.astype(np.uint32) * np.uint32(374761393)
        ^ iy.astype(np.uint32) * np.uint32(668265263)
        ^ np.uint32((int(seed) * 2246822519) & 0xFFFFFFFF)
    )
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = h ^ (h >> np.uint32(16))
    return (h & np.uint32(0xFFFFFF)).astype(np.float32) / np.float32(16777216.0)


def value_noise_3d(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth quintic-interpolated 3D value noise in [0, 1], p shape (N, 3)."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    ix = np.floor(x).astype(np.int32)
    iy = np.floor(y).astype(np.int32)
    iz = np.floor(z).astype(np.int32)
    fx = (x - ix).astype(np.float32)
    fy = (y - iy).astype(np.float32)
    fz = (z - iz).astype(np.float32)
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    uz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0)

    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)

    c00 = c000 + (c100 - c000) * ux
    c10 = c010 + (c110 - c010) * ux
    c01 = c001 + (c101 - c001) * ux
    c11 = c011 + (c111 - c011) * ux
    c0 = c00 + (c10 - c00) * uy
    c1 = c01 + (c11 - c01) * uy
    return (c0 + (c1 - c0) * uz).astype(np.float32)


def fbm_3d(p: np.ndarray, octaves: int = 4, seed: int = 17) -> np.ndarray:
    """Multi-octave 3D fBm normalized to [0, 1], p shape (N, 3)."""
    acc = np.zeros(len(p), dtype=np.float32)
    amp = np.float32(0.5)
    freq = np.float32(1.0)
    norm = np.float32(0.0)
    for o in range(int(max(1, min(6, octaves)))):
        acc += amp * value_noise_3d(p * freq, seed=seed + o * 31)
        norm += amp
        freq *= np.float32(2.03)
        amp *= np.float32(0.5)
    return (acc / max(float(norm), 1e-6)).astype(np.float32)


def voronoi_3d(p: np.ndarray, seed: int = 43) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3D Worley/Voronoi noise returning (f1, edge_dist=f2-f1, cell_id_hash) for p shape (N, 3)."""
    ix = np.floor(p[:, 0]).astype(np.int32)
    iy = np.floor(p[:, 1]).astype(np.int32)
    iz = np.floor(p[:, 2]).astype(np.int32)
    fx = (p[:, 0] - ix).astype(np.float32)
    fy = (p[:, 1] - iy).astype(np.float32)
    fz = (p[:, 2] - iz).astype(np.float32)

    f1 = np.full(len(p), 10.0, dtype=np.float32)
    f2 = np.full(len(p), 10.0, dtype=np.float32)
    cid = np.zeros(len(p), dtype=np.float32)

    for dz in (-1, 0, 1):
        nz = iz + dz
        for dy in (-1, 0, 1):
            ny = iy + dy
            for dx in (-1, 0, 1):
                nx = ix + dx
                jx = _hash3(nx, ny, nz, seed + 1) * np.float32(0.84) + np.float32(0.08) + np.float32(dx)
                jy = _hash3(nx, ny, nz, seed + 7) * np.float32(0.84) + np.float32(0.08) + np.float32(dy)
                jz = _hash3(nx, ny, nz, seed + 19) * np.float32(0.84) + np.float32(0.08) + np.float32(dz)
                rx = jx - fx
                ry = jy - fy
                rz = jz - fz
                d2 = rx * rx + ry * ry + rz * rz
                closer1 = d2 < f1
                closer2 = (~closer1) & (d2 < f2)
                if closer1.any():
                    f2 = np.where(closer1, f1, f2)
                    f1 = np.where(closer1, d2, f1)
                    cid = np.where(closer1, _hash3(nx, ny, nz, seed + 97), cid)
                if closer2.any():
                    f2 = np.where(closer2, d2, f2)

    s1 = np.sqrt(np.maximum(f1, 0.0))
    s2 = np.sqrt(np.maximum(f2, 0.0))
    return s1.astype(np.float32), np.clip(s2 - s1, 0.0, 2.0).astype(np.float32), cid.astype(np.float32)


def _triplanar_weights(n_local: np.ndarray, sharpness: float = 6.0) -> np.ndarray:
    w = np.power(np.maximum(np.abs(n_local), 1e-4), np.float32(sharpness))
    w /= np.maximum(w.sum(axis=-1, keepdims=True), 1e-6)
    return w.astype(np.float32)


def _armor_panel_2d(
    u: np.ndarray,
    v: np.ndarray,
    panel_size: float,
    seam_width: float,
    rivet_spacing: float,
    rivet_radius: float,
    sub_split: float,
    vent_chance: float,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-scale hard-surface armour panels with recessed seams, bevel shoulders, rivets, and vents."""
    ps = max(float(panel_size), 1e-3)
    su = u / np.float32(ps)
    sv = v / np.float32(ps)
    gx = np.floor(su).astype(np.int32)
    gy = np.floor(sv).astype(np.int32)
    lu = (su - gx).astype(np.float32)
    lv = (sv - gy).astype(np.float32)

    h_split = _hash2(gx, gy, seed + 3)
    h_dir = _hash2(gx, gy, seed + 11)
    h_pos = _hash2(gx, gy, seed + 23) * np.float32(0.34) + np.float32(0.33)

    do_split = h_split < np.float32(sub_split)
    split_u = do_split & (h_dir < np.float32(0.5))
    split_v = do_split & (~split_u)

    sub_id = np.zeros_like(gx)
    pu = lu.copy()
    pv = lv.copy()
    w_u = np.ones_like(lu)
    w_v = np.ones_like(lv)

    hi_u = split_u & (lu >= h_pos)
    lo_u = split_u & (lu < h_pos)
    pu = np.where(lo_u, lu, np.where(hi_u, lu - h_pos, pu))
    w_u = np.where(lo_u, h_pos, np.where(hi_u, np.float32(1.0) - h_pos, w_u))
    sub_id = np.where(hi_u, 1, sub_id)

    hi_v = split_v & (lv >= h_pos)
    lo_v = split_v & (lv < h_pos)
    pv = np.where(lo_v, lv, np.where(hi_v, lv - h_pos, pv))
    w_v = np.where(lo_v, h_pos, np.where(hi_v, np.float32(1.0) - h_pos, w_v))
    sub_id = np.where(hi_v, 2, sub_id)

    mu = pu * np.float32(ps)
    mv = pv * np.float32(ps)
    mw_u = w_u * np.float32(ps)
    mw_v = w_v * np.float32(ps)

    du = np.minimum(mu, np.maximum(mw_u - mu, 0.0))
    dv = np.minimum(mv, np.maximum(mw_v - mv, 0.0))
    d_border = np.minimum(du, dv)

    sw = max(float(seam_width) * ps, 1e-4)
    # Crisp machined groove core + tight chamfer bevel (no wide blurry plaid halo)
    seam = np.float32(1.0) - _smoothstep(sw * 0.42, sw * 0.85, d_border)
    bevel = _smoothstep(sw * 0.72, sw * 1.15, d_border) * (np.float32(1.0) - _smoothstep(sw * 1.15, sw * 1.95, d_border))

    rivet = np.zeros_like(du)
    if rivet_spacing > 1e-4 and rivet_radius > 1e-5:
        rsp = max(float(rivet_spacing) * ps * 2.5, sw * 3.0)
        rrad = max(float(rivet_radius) * ps * 2.2, sw * 0.65)
        margin = sw * 2.6 + rrad
        on_h = (mw_u > margin * 2.4) & (mw_v > margin * 2.4)
        if on_h.any():
            mu_clamped = np.clip(mu, margin, np.maximum(mw_u - margin, margin))
            mv_clamped = np.clip(mv, margin, np.maximum(mw_v - margin, margin))
            ru = np.clip(np.round((mu_clamped - margin) / rsp) * rsp + margin, margin, np.maximum(mw_u - margin, margin))
            rv_near = np.where(mv < mw_v * 0.5, margin, mw_v - margin)
            dist_h = np.hypot(mu - ru, mv - rv_near)
            rv = np.clip(np.round((mv_clamped - margin) / rsp) * rsp + margin, margin, np.maximum(mw_v - margin, margin))
            ru_near = np.where(mu < mw_u * 0.5, margin, mw_u - margin)
            dist_v = np.hypot(mu - ru_near, mv - rv)
            rdist = np.minimum(dist_h, dist_v)
            r_dome = np.clip(np.float32(1.0) - (rdist / np.float32(rrad)) ** 2, 0.0, 1.0)
            rivet = np.where(on_h, np.sqrt(r_dome), np.float32(0.0))

    vent = np.zeros_like(du)
    if vent_chance > 1e-3:
        hv = _hash2(gx * 3 + sub_id, gy * 5 + sub_id, seed + 61)
        is_vent_panel = (hv < np.float32(vent_chance)) & (mw_u > ps * 0.42) & (mw_v > ps * 0.42)
        if is_vent_panel.any():
            nu = mu / np.maximum(mw_u, 1e-4)
            nv = mv / np.maximum(mw_v, 1e-4)
            in_vent = is_vent_panel & (nu > 0.24) & (nu < 0.76) & (nv > 0.28) & (nv < 0.72)
            slot_wave = np.sin(nv * np.float32(math.tau * 7.0))
            louver = _smoothstep(-0.15, 0.25, slot_wave)
            vent = np.where(in_vent, np.float32(0.85) * (np.float32(1.0) - louver * np.float32(0.55)), np.float32(0.0))

    p_hash = _hash2(gx * 7 + sub_id, gy * 11 - sub_id, seed + 41)
    panel_tone = np.float32(0.5) + (p_hash - np.float32(0.5)) * np.float32(0.24)
    # Subtle micro-brushed directional variation across each individual plate
    seam_mask = np.clip(np.maximum(seam, vent), 0.0, 1.0)
    tone = panel_tone * (np.float32(1.0) - seam * np.float32(0.82))
    tone = tone * (np.float32(1.0) - vent * np.float32(0.68))
    tone = np.clip(tone + bevel * np.float32(0.10) + rivet * np.float32(0.18), 0.0, 1.0)

    height = (
        np.float32(0.16)
        - seam * np.float32(0.98)
        + bevel * np.float32(0.22)
        + rivet * np.float32(0.52)
        - vent * np.float32(0.68)
    )
    return tone.astype(np.float32), np.clip(height, -1.0, 1.0).astype(np.float32), seam_mask.astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 3 Mask Evaluation (solely from Stage 2 geometry bakes & 3D fields)
# ---------------------------------------------------------------------------

def evaluate_mask(
    mask_spec: dict[str, Any] | None,
    *,
    pos_ws: np.ndarray,
    nor_ws: np.ndarray,
    ao: np.ndarray,
    curvature: np.ndarray,
    thickness: np.ndarray,
    local_norm: np.ndarray,
    part_name: str,
    part_id_val: int,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    longest: float,
    proximity: dict[str, np.ndarray],
) -> np.ndarray:
    """Evaluate a declarative mask tree over N covered samples of a part. Returns float32 in [0, 1]."""
    n = len(pos_ws)
    if not mask_spec:
        raise ValueError("Layer mask cannot be empty")

    kw = dict(
        pos_ws=pos_ws, nor_ws=nor_ws, ao=ao, curvature=curvature, thickness=thickness,
        local_norm=local_norm, part_name=part_name, part_id_val=part_id_val,
        bbox_min=bbox_min, bbox_max=bbox_max, longest=longest, proximity=proximity,
    )

    op = mask_spec.get("op")
    if op:
        op_l = str(op).lower()
        if op_l in ("and", "multiply"):
            acc = np.ones(n, dtype=np.float32)
            for sub in mask_spec.get("masks", []):
                acc *= evaluate_mask(sub, **kw)
            return np.clip(acc, 0.0, 1.0)
        if op_l == "or":
            acc = np.zeros(n, dtype=np.float32)
            for sub in mask_spec.get("masks", []):
                acc = np.maximum(acc, evaluate_mask(sub, **kw))
            return np.clip(acc, 0.0, 1.0)
        if op_l == "invert":
            return np.clip(np.float32(1.0) - evaluate_mask(mask_spec["mask"], **kw), 0.0, 1.0)
        if op_l == "subtract":
            return np.clip(evaluate_mask(mask_spec["a"], **kw) - evaluate_mask(mask_spec["b"], **kw), 0.0, 1.0)
        if op_l == "remap":
            m = evaluate_mask(mask_spec["mask"], **kw)
            il, ih = float(mask_spec["in_low"]), float(mask_spec["in_high"])
            ol, oh = float(mask_spec["out_low"]), float(mask_spec["out_high"])
            t = np.clip((m - np.float32(il)) / np.float32(max(abs(ih - il), 1e-6)), 0.0, 1.0) if ih >= il else np.clip((np.float32(il) - m) / np.float32(max(abs(il - ih), 1e-6)), 0.0, 1.0)
            return np.clip(np.float32(ol) + t * np.float32(oh - ol), 0.0, 1.0).astype(np.float32)
        if op_l == "smoothstep":
            m = evaluate_mask(mask_spec["mask"], **kw)
            return _smoothstep(float(mask_spec["low"]), float(mask_spec["high"]), m)
        raise ValueError(f"Unknown mask op {op!r}")

    src = str(mask_spec["source"]).lower()
    low = float(mask_spec.get("low", 0.0))
    high = float(mask_spec.get("high", 1.0))
    invert = bool(mask_spec.get("invert", False))

    if src == "all":
        raw = np.ones(n, dtype=np.float32)
    elif src == "curvature_convex":
        raw = _smoothstep(low, high, np.maximum(curvature, 0.0))
    elif src == "curvature_concave":
        raw = _smoothstep(low, high, np.maximum(-curvature, 0.0))
    elif src == "ao":
        field = ao if mask_spec.get("raw") else (np.float32(1.0) - ao)
        raw = _smoothstep(low, high, field)
    elif src == "thickness":
        raw = _smoothstep(low, high, thickness)
    elif src == "normal_up":
        raw = _smoothstep(low, high, nor_ws[:, 2])
    elif src == "normal_dir":
        d = np.asarray(mask_spec["dir"], dtype=np.float32)
        d = d / max(float(np.linalg.norm(d)), 1e-6)
        raw = _smoothstep(low, high, nor_ws @ d)
    elif src == "height_gradient":
        if str(mask_spec.get("space", "world")).lower() == "part":
            ax = int(mask_spec.get("axis", 2)) % 3
            h = local_norm[:, ax]
        else:
            z0 = float(bbox_min[2])
            zspan = max(float(bbox_max[2] - bbox_min[2]), 1e-4)
            h = np.clip((pos_ws[:, 2] - np.float32(z0)) / np.float32(zspan), 0.0, 1.0)
        raw = _smoothstep(low, high, h)
    elif src == "noise_3d":
        sc = np.float32(mask_spec["scale"])
        octs = int(mask_spec["octaves"])
        seed = int(mask_spec.get("seed", 29))
        p_norm = pos_ws / np.float32(max(float(longest), 1e-4))
        raw = _smoothstep(low, high, fbm_3d(p_norm * sc, octaves=octs, seed=seed))
    elif src == "cells_3d":
        sc = np.float32(mask_spec["scale"])
        seed = int(mask_spec.get("seed", 43))
        mode = str(mask_spec["mode"]).lower()
        p_norm = pos_ws / np.float32(max(float(longest), 1e-4))
        f1, edge_d, cid = voronoi_3d(p_norm * sc, seed=seed)
        if mode == "cell":
            field = cid
        elif mode == "center":
            field = np.clip(np.float32(1.0) - f1, 0.0, 1.0)
        else:
            field = np.clip(np.float32(1.0) - edge_d * np.float32(2.5), 0.0, 1.0)
        raw = _smoothstep(low, high, field)
    elif src == "part_id":
        matched = False
        if "id" in mask_spec and int(mask_spec["id"]) == int(part_id_val):
            matched = True
        if "parts" in mask_spec:
            pats = mask_spec["parts"]
            if isinstance(pats, str):
                pats = [pats]
            for pat in pats:
                if pat == part_name or re.search(str(pat), part_name, re.I):
                    matched = True
                    break
        raw = np.ones(n, dtype=np.float32) if matched else np.zeros(n, dtype=np.float32)
    elif src == "edge_band":
        ax = int(mask_spec["axis"]) % 3
        feather = max(float(mask_spec["feather"]), 1e-4)
        c = local_norm[:, ax]
        if "from_edge" in mask_spec:
            w_edge = float(mask_spec["from_edge"])
            d_edge = np.minimum(c, np.float32(1.0) - c)
            raw = np.float32(1.0) - _smoothstep(max(0.0, w_edge - feather), w_edge + feather, d_edge)
        else:
            b0, b1 = float(mask_spec["band"][0]), float(mask_spec["band"][1])
            raw = _smoothstep(b0 - feather, b0 + feather, c) * (np.float32(1.0) - _smoothstep(b1 - feather, b1 + feather, c))
    elif src == "near_part":
        pts = mask_spec["parts"]
        if isinstance(pts, str):
            pts = [pts]
        acc = np.zeros(n, dtype=np.float32)
        for p in pts:
            pf = proximity.get(f"part:{str(p).strip().lower()}")
            if pf is not None:
                acc = np.maximum(acc, pf)
        raw = _smoothstep(low, high, acc)
    elif src == "near_material":
        tag = str(mask_spec["tag"]).lower()
        pfield = proximity.get(tag)
        if pfield is None:
            raw = np.zeros(n, dtype=np.float32)
        else:
            raw = _smoothstep(low, high, pfield)
    else:
        raise ValueError(f"Unknown mask source {src!r}")

    if invert:
        raw = np.float32(1.0) - raw
    return np.clip(raw, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 4 Explicit Layer Evaluation (All 18 Layer Types)
# ---------------------------------------------------------------------------

def _mix_two_tone(col_a: np.ndarray, col_b: np.ndarray, pval: np.ndarray, var: float, *, direct: bool = False) -> np.ndarray:
    if direct:
        return np.clip(col_a[None, :] * (np.float32(1.0) - pval[:, None]) + col_b[None, :] * pval[:, None], 0.0, 1.0).astype(np.float32)
    if var <= 1e-5:
        return np.broadcast_to(col_a, (len(pval), 3)).astype(np.float32).copy()
    mix_t = np.clip(np.float32(0.5) + (pval - np.float32(0.5)) * np.float32(1.8), 0.0, 1.0)
    sec_w = np.clip((np.float32(0.5) - mix_t) * np.float32(2.0 * min(var * 3.0, 0.85)), 0.0, 0.85)
    hi_boost = np.clip((mix_t - np.float32(0.5)) * np.float32(2.0 * var), -0.35, 0.45)
    c = col_a[None, :] * (np.float32(1.0) - sec_w[:, None]) + col_b[None, :] * sec_w[:, None]
    return np.clip(c * (np.float32(1.0) + hi_boost[:, None]), 0.0, 1.0).astype(np.float32)


def _eval_layer_pattern_and_height(
    layer: dict[str, Any],
    pos_ws: np.ndarray,
    nor_ws: np.ndarray,
    pos_local: np.ndarray,
    nor_local: np.ndarray,
    local_norm: np.ndarray,
    axis_info: dict[str, Any],
    longest: float,
    seed: int,
    prepared_painted: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate pattern scalar `pval` in [0,1], `hval` in [-1,1], plus optional `(painted_rgb, painted_rough)`."""
    ltype = layer["type"]
    n = len(pos_ws)
    if n == 0:
        z = np.zeros(0, np.float32)
        return z, z, None, None

    inv_l = np.float32(1.0 / max(float(longest), 1e-4))
    p_norm = pos_ws * inv_l
    centroid = np.asarray(axis_info.get("centroid") or [0.0, 0.0, 0.0], dtype=np.float32)
    pos_rel = pos_ws - centroid
    pl_norm = pos_local * inv_l

    def _dir_frame(direction_spec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        db = resolve_direction_basis(direction_spec, axis_info)
        pos_d = pos_rel @ db.T
        nor_d = nor_ws @ db.T
        return db, pos_d, nor_d, pos_d * inv_l

    if ltype == "base":
        return np.full(n, 0.5, np.float32), np.zeros(n, np.float32), None, None

    if ltype == "noise":
        sc = np.float32(layer["scale"])
        octs = int(layer["octaves"])
        val = fbm_3d(p_norm * sc, octaves=octs, seed=seed + 13)
        return val, (val * np.float32(2.0) - np.float32(1.0)), None, None

    if ltype == "brush":
        sc = np.float32(layer["scale"])
        _, _, _, pd = _dir_frame(layer["direction"])
        warp = fbm_3d(pd * (sc * np.float32(0.55)), octaves=2, seed=seed + 83)
        q = np.stack([
            pd[:, 0] * (sc * np.float32(0.36)) + warp * np.float32(0.6),
            pd[:, 1] * (sc * np.float32(1.55)) + warp * np.float32(0.4),
            pd[:, 2] * (sc * np.float32(1.55)),
        ], axis=-1)
        dabs = fbm_3d(q, octaves=3, seed=seed + 89)
        bristle = value_noise_3d(np.stack([
            pd[:, 0] * (sc * np.float32(0.55)),
            pd[:, 1] * (sc * np.float32(6.5)),
            pd[:, 2] * (sc * np.float32(6.5)),
        ], axis=-1), seed=seed + 97)
        stepped = np.floor(dabs * np.float32(5.0)) / np.float32(5.0)
        val = np.clip(dabs * np.float32(0.55) + stepped * np.float32(0.30) + bristle * np.float32(0.15), 0.0, 1.0)
        ht = (val - np.float32(0.5)) * np.float32(1.7) + (bristle - np.float32(0.5)) * np.float32(0.45)
        return val.astype(np.float32), np.clip(ht, -1.0, 1.0).astype(np.float32), None, None

    if ltype == "grain":
        sc = np.float32(layer["scale"])
        rf = np.float32(layer["ring_freq"])
        aniso = np.float32(max(float(layer["anisotropy"]), 1.0))
        _, _, _, pd = _dir_frame(layer["direction"])
        q = np.stack([
            pd[:, 0] * (sc / aniso),
            pd[:, 1] * sc,
            pd[:, 2] * sc,
        ], axis=-1)
        if rf > 1e-4:
            warp = fbm_3d(q * np.float32(0.55), octaves=3, seed=seed + 21)
            rad = np.hypot(pd[:, 1] + warp * np.float32(0.14), pd[:, 2] + warp * np.float32(0.14))
            rings = np.float32(0.5) + np.float32(0.5) * np.sin(rad * rf * np.float32(math.tau) + warp * np.float32(4.5))
            rings = np.power(np.clip(rings, 0.0, 1.0), np.float32(1.4))
            fibers = value_noise_3d(np.stack([
                pd[:, 0] * (sc * np.float32(0.35)),
                pd[:, 1] * (sc * np.float32(3.5)),
                pd[:, 2] * (sc * np.float32(3.5)),
            ], axis=-1), seed=seed + 29)
            val = np.clip(rings * np.float32(0.68) + fibers * np.float32(0.32), 0.0, 1.0)
        else:
            # Fine brushed metallic streaks
            fine = fbm_3d(q, octaves=3, seed=seed + 53)
            micro = value_noise_3d(q * np.float32(2.8), seed=seed + 61)
            val = np.clip(fine * np.float32(0.70) + micro * np.float32(0.30), 0.0, 1.0)
        return val.astype(np.float32), (val * np.float32(2.0) - np.float32(1.0)), None, None

    if ltype == "planks":
        pw = max(float(layer["plank_width"]), 0.02)
        pl = max(float(layer["plank_length"]), 0.08)
        gsc = np.float32(layer["grain_scale"])
        sw = max(float(layer["seam_width"]), 0.005)
        _, _, nor_d, pd = _dir_frame(layer["direction"])
        w = _triplanar_weights(nor_d, sharpness=6.0)

        def _plank_plane(u_c: np.ndarray, v_c: np.ndarray):
            row = np.floor(v_c / np.float32(pw)).astype(np.int32)
            stagger = _hash2(row, np.zeros_like(row), seed + 5) * np.float32(pl)
            u_s = u_c + stagger
            col = np.floor(u_s / np.float32(pl)).astype(np.int32)
            lv = (v_c / np.float32(pw)) - row
            lu = (u_s / np.float32(pl)) - col
            dv = np.minimum(lv, np.float32(1.0) - lv)
            du = np.minimum(lu, np.float32(1.0) - lu) * np.float32(pl / pw)
            d_edge = np.minimum(dv, du)
            seam = np.float32(1.0) - _smoothstep(sw * 0.35, sw * 1.15, d_edge)
            ph = _hash2(col, row, seed + 17)
            phase = _hash2(col, row, seed + 37) * np.float32(12.0)
            q = np.stack([u_s * (gsc * np.float32(0.32)), v_c * (gsc * np.float32(2.4)) + phase, np.zeros_like(u_s)], axis=-1)
            grain = fbm_3d(q, octaves=3, seed=seed + 41)
            fibers = fbm_3d(np.stack([u_s * (gsc * np.float32(0.8)), v_c * (gsc * np.float32(9.5)) + phase, np.zeros_like(u_s)], axis=-1), octaves=2, seed=seed + 53)
            rings = np.float32(0.5) + np.float32(0.5) * np.sin((v_c * gsc * np.float32(4.2) + grain * np.float32(5.2) + phase))
            rings = np.power(np.clip(rings, 0.0, 1.0), np.float32(1.5))
            plank_val = np.clip(np.float32(0.20) + ph * np.float32(0.28) + rings * np.float32(0.38) + fibers * np.float32(0.18), 0.0, 1.0)
            val = plank_val * (np.float32(1.0) - seam * np.float32(0.76))
            ht = (rings - np.float32(0.5)) * np.float32(0.45) + (fibers - np.float32(0.5)) * np.float32(0.30) - seam * np.float32(0.95)
            return val, ht

        # Planks & long seams run strictly along pd[:, 0] (e_dir) on both front/back and side planes
        v0, h0 = _plank_plane(pd[:, 0], pd[:, 1])
        v1, h1 = _plank_plane(pd[:, 0], pd[:, 2])
        v2, h2 = _plank_plane(pd[:, 1], pd[:, 2])
        val = w[:, 2] * v0 + w[:, 1] * v1 + w[:, 0] * v2
        ht = w[:, 2] * h0 + w[:, 1] * h1 + w[:, 0] * h2
        return np.clip(val, 0.0, 1.0).astype(np.float32), np.clip(ht, -1.0, 1.0).astype(np.float32), None, None

    if ltype == "weave":
        freq = np.float32(layer["thread_freq"])
        _, _, nor_d, pd = _dir_frame(layer["direction"])
        w = _triplanar_weights(nor_d, sharpness=6.0)

        def _weave(u_c, v_c):
            su = np.sin(u_c * freq * np.float32(math.tau))
            sv = np.sin(v_c * freq * np.float32(math.tau))
            checker = np.sign(np.sin(u_c * freq * np.float32(math.pi)) * np.sin(v_c * freq * np.float32(math.pi)))
            h = np.float32(0.5) * (su * (np.float32(0.5) + np.float32(0.5) * checker) + sv * (np.float32(0.5) - np.float32(0.5) * checker))
            return np.clip(np.float32(0.5) + h * np.float32(0.45), 0.0, 1.0), h

        v0, h0 = _weave(pd[:, 0], pd[:, 1])
        v1, h1 = _weave(pd[:, 0], pd[:, 2])
        v2, h2 = _weave(pd[:, 1], pd[:, 2])
        val = w[:, 2] * v0 + w[:, 1] * v1 + w[:, 0] * v2
        ht = w[:, 2] * h0 + w[:, 1] * h1 + w[:, 0] * h2
        macro = fbm_3d(p_norm * np.float32(6.0), octaves=2, seed=seed + 59)
        val = np.clip(val * np.float32(0.75) + macro * np.float32(0.25), 0.0, 1.0)
        return val.astype(np.float32), np.clip(ht, -1.0, 1.0).astype(np.float32), None, None

    if ltype == "stripes":
        sw = max(float(layer["stripe_width"]), 0.01)
        duty = float(np.clip(layer["duty"], 0.05, 0.95))
        wfreq = float(layer["weave_freq"])
        _, _, nor_d, pd = _dir_frame(layer["direction"])
        w = _triplanar_weights(nor_d, sharpness=6.0)

        def _stripe_1d(coord: np.ndarray) -> np.ndarray:
            d = coord / np.float32(sw)
            f = d - np.floor(d)
            e = np.float32(0.036)
            return _smoothstep(duty - e, duty + e, f) * (np.float32(1.0) - _smoothstep(1.0 - e, 1.0, f))

        # Stripes alternate across pd[:, 1] (e_perp) so stripe edges run strictly along e_dir!
        s_front = _stripe_1d(pd[:, 1])
        s_side = _stripe_1d(pd[:, 2])
        val = (w[:, 2] + w[:, 0]) * s_front + w[:, 1] * s_side
        ht = (np.float32(0.5) - val) * np.float32(0.28)
        if wfreq > 0.0:
            wv, wht, _, _ = _eval_layer_pattern_and_height(
                {"type": "weave", "thread_freq": wfreq, "direction": layer["direction"]},
                pos_ws, nor_ws, pos_local, nor_local, local_norm, axis_info, longest, seed + 7,
            )
            val = np.clip(val + (wv - np.float32(0.5)) * np.float32(0.08), 0.0, 1.0)
            ht = np.clip(ht + wht * np.float32(0.65), -1.0, 1.0)
        return val.astype(np.float32), ht.astype(np.float32), None, None

    if ltype == "panels":
        ps = float(layer["panel_size"])
        sw = float(layer["seam_width"])
        rsp = float(layer["rivet_spacing"])
        rrad = float(layer["rivet_radius"])
        sub = float(layer["sub_split"])
        vent = float(layer["vent_chance"])
        # Use canonical part frame [X, Y, Z] so panel seams never flip arbitrarily on square panels
        frame_b = np.asarray(
            axis_info.get("frame_axes") or [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        pf_norm = (pos_rel @ frame_b.T) * inv_l
        nf = nor_ws @ frame_b.T
        w = _triplanar_weights(nf, sharpness=6.0)
        t_xy, h_xy, _ = _armor_panel_2d(pf_norm[:, 0], pf_norm[:, 1], ps, sw, rsp, rrad, sub, vent, seed=seed + 101)
        t_xz, h_xz, _ = _armor_panel_2d(pf_norm[:, 0], pf_norm[:, 2], ps, sw, rsp, rrad, sub, vent, seed=seed + 211)
        t_yz, h_yz, _ = _armor_panel_2d(pf_norm[:, 1], pf_norm[:, 2], ps, sw, rsp, rrad, sub, vent, seed=seed + 307)
        val = w[:, 2] * t_xy + w[:, 1] * t_xz + w[:, 0] * t_yz
        ht = w[:, 2] * h_xy + w[:, 1] * h_xz + w[:, 0] * h_yz
        # Fine rolled micro-grain in height relief without washing out plate albedo
        micro = fbm_3d(p_norm * np.float32(34.0), octaves=3, seed=seed + 313)
        val = np.clip(val + (micro - np.float32(0.5)) * np.float32(0.045), 0.0, 1.0)
        ht = np.clip(ht + (micro - np.float32(0.5)) * np.float32(0.12), -1.0, 1.0)
        return val.astype(np.float32), ht.astype(np.float32), None, None

    if ltype == "trim":
        db = resolve_direction_basis(layer["direction"], axis_info)
        e_across = db[1].copy()
        dom = int(np.argmax(np.abs(e_across)))
        if float(e_across[dom]) < 0.0:
            e_across = -e_across
        wmin = np.asarray(axis_info.get("world_min") or pos_ws.min(axis=0), dtype=np.float32)
        wmax = np.asarray(axis_info.get("world_max") or pos_ws.max(axis=0), dtype=np.float32)
        corners = np.array(
            [[x, y, z] for x in (wmin[0], wmax[0]) for y in (wmin[1], wmax[1]) for z in (wmin[2], wmax[2])],
            dtype=np.float32,
        )
        c_proj = corners @ e_across
        c_min, c_max = float(c_proj.min()), float(c_proj.max())
        c = np.clip(((pos_ws @ e_across) - np.float32(c_min)) / np.float32(max(c_max - c_min, 1e-4)), 0.0, 1.0)
        lo, hi = float(layer["band"][0]), float(layer["band"][1])
        bdark = float(layer["border_dark"])
        dist_lo = np.abs(c - np.float32(lo))
        dist_hi = np.abs(c - np.float32(hi))
        pin = np.float32(1.0) - _smoothstep(bdark * 0.3, bdark, np.minimum(dist_lo, dist_hi))
        mottle = fbm_3d(p_norm * np.float32(14.0), octaves=3, seed=seed + 71)
        val = np.clip(np.float32(0.52) + (mottle - np.float32(0.5)) * np.float32(0.20) - pin * np.float32(0.48), 0.0, 1.0)
        ht = np.float32(0.20) - pin * np.float32(0.65)
        return val.astype(np.float32), ht.astype(np.float32), None, None

    if ltype == "wear":
        sc = np.float32(layer["scale"])
        aniso = np.float32(max(float(layer["scratch_anisotropy"]), 1.0))
        q1 = np.stack([pl_norm[:, 0] * (sc / aniso), pl_norm[:, 1] * sc, pl_norm[:, 2] * sc], axis=-1)
        q2 = np.stack([pl_norm[:, 0] * sc, pl_norm[:, 1] * (sc / aniso), pl_norm[:, 2] * sc], axis=-1)
        s1_raw = fbm_3d(q1, octaves=3, seed=seed + 113)
        s2_raw = value_noise_3d(q2 * np.float32(1.9), seed=seed + 127)
        chip_raw = fbm_3d(p_norm * (sc * np.float32(0.7)), octaves=3, seed=seed + 139)
        # Crisp high-contrast micro-scratches & jagged paint chips instead of uniform mid-grey fog
        s1 = _smoothstep(0.52, 0.78, s1_raw)
        s2 = _smoothstep(0.58, 0.84, s2_raw)
        chip = _smoothstep(0.42, 0.64, chip_raw)
        scratches = np.maximum(s1, s2 * np.float32(0.85))
        val = np.clip(np.maximum(chip * np.float32(0.75), scratches), 0.0, 1.0)
        ht = (chip * np.float32(0.5) - scratches * np.float32(0.85))
        return val.astype(np.float32), np.clip(ht, -1.0, 1.0).astype(np.float32), None, None

    if ltype == "dirt":
        sc = np.float32(layer["scale"])
        octs = int(layer["octaves"])
        macro_raw = fbm_3d(p_norm * sc, octaves=octs, seed=seed + 167)
        # Organic clumped grime contrast rather than flat uniform haze
        macro = _smoothstep(0.20, 0.82, macro_raw)
        grit = value_noise_3d(p_norm * (sc * np.float32(3.5)), seed=seed + 179)
        val = np.clip(macro * np.float32(0.74) + grit * np.float32(0.26), 0.0, 1.0)
        ht = (val - np.float32(0.5)) * np.float32(1.4)
        return val.astype(np.float32), np.clip(ht, -1.0, 1.0).astype(np.float32), None, None

    if ltype == "cracks":
        sc = np.float32(layer["scale"])
        cw = float(layer["crack_width"])
        warp_amp = np.float32(layer["warp"])
        mode = str(layer["mode"]).lower()
        if warp_amp > 1e-4:
            w1 = fbm_3d(p_norm * (sc * np.float32(0.85)), octaves=3, seed=seed + 149)
            pw = p_norm * sc + np.stack([w1, w1 * np.float32(0.7), -w1 * np.float32(0.5)], axis=-1) * warp_amp
        else:
            pw = p_norm * sc
        f1, edge_d, cid = voronoi_3d(pw, seed=seed + 157)
        if mode == "cracks":
            crack = np.float32(1.0) - _smoothstep(0.0, max(cw, 0.01), edge_d)
            val = crack
            ht = -val
            return val.astype(np.float32), ht.astype(np.float32), None, None
        if mode == "facets":
            ridge = np.float32(1.0) - _smoothstep(0.0, max(cw, 0.02), edge_d)
            micro = fbm_3d(p_norm * (sc * np.float32(2.8)), octaves=3, seed=seed + 137)
            val = np.clip(cid * np.float32(0.55) + micro * np.float32(0.22) + ridge * np.float32(0.38), 0.0, 1.0)
            ht = (cid - np.float32(0.5)) * np.float32(0.90) + (np.float32(0.5) - f1) * np.float32(0.65) + ridge * np.float32(0.30)
            return val.astype(np.float32), np.clip(ht, -1.0, 1.0).astype(np.float32), None, None
        # mode == "veins"
        macro = fbm_3d(p_norm * sc, octaves=4, seed=seed + 181)
        vein = np.float32(0.5) + np.float32(0.5) * np.sin((p_norm[:, 2] * sc * np.float32(2.5) + macro * np.float32(5.0)))
        val = np.clip(macro * np.float32(0.55) + vein * np.float32(0.25) + edge_d * np.float32(0.20), 0.0, 1.0)
        ht = (macro - np.float32(0.5)) * np.float32(0.9) - (np.float32(1.0) - _smoothstep(0.0, max(cw, 0.02), edge_d)) * np.float32(0.45)
        return val.astype(np.float32), np.clip(ht, -1.0, 1.0).astype(np.float32), None, None

    if ltype == "masonry":
        bw = max(float(layer["brick_width"]), 0.02)
        bh = max(float(layer["brick_height"]), 0.01)
        mw = float(np.clip(layer["mortar_width"], 0.01, 0.35))
        _, _, nor_d, pd = _dir_frame(layer["direction"])
        w = _triplanar_weights(nor_d, sharpness=6.0)

        def _bricks(u_c, v_c):
            row = np.floor(v_c / np.float32(bh)).astype(np.int32)
            u_off = u_c + (row & 1).astype(np.float32) * np.float32(bw * 0.5)
            col = np.floor(u_off / np.float32(bw)).astype(np.int32)
            lu = (u_off / np.float32(bw)) - col
            lv = (v_c / np.float32(bh)) - row
            dv = np.minimum(lv, np.float32(1.0) - lv)
            du = np.minimum(lu, np.float32(1.0) - lu) * np.float32(bw / bh)
            mortar = np.float32(1.0) - _smoothstep(mw * 0.4, mw * 1.1, np.minimum(du, dv))
            bh_val = _hash2(col, row, seed + 163)
            val = bh_val * np.float32(0.55) * (np.float32(1.0) - mortar) + mortar * np.float32(0.95)
            ht = np.float32(0.35) * (np.float32(1.0) - mortar) - mortar * np.float32(0.85)
            return val, ht

        v0, h0 = _bricks(pd[:, 0], pd[:, 1])
        v1, h1 = _bricks(pd[:, 0], pd[:, 2])
        v2, h2 = _bricks(pd[:, 1], pd[:, 2])
        val = w[:, 2] * v0 + w[:, 1] * v1 + w[:, 0] * v2
        ht = w[:, 2] * h0 + w[:, 1] * h1 + w[:, 0] * h2
        grit = fbm_3d(p_norm * np.float32(18.0), octaves=3, seed=seed + 173)
        return (
            np.clip(val + (grit - np.float32(0.5)) * np.float32(0.14), 0.0, 1.0).astype(np.float32),
            np.clip(ht + (grit - np.float32(0.5)) * np.float32(0.25), -1.0, 1.0).astype(np.float32),
            None,
            None,
        )

    if ltype == "pebble":
        sc = np.float32(layer["scale"])
        f1, edge_d, _ = voronoi_3d(p_norm * sc, seed=seed + 199)
        pebble = np.clip(np.float32(1.0) - f1 * np.float32(1.25), 0.0, 1.0)
        crease = np.float32(1.0) - _smoothstep(0.0, 0.18, edge_d)
        macro = fbm_3d(p_norm * np.float32(5.0), octaves=3, seed=seed + 203)
        val = np.clip(np.float32(0.35) + macro * np.float32(0.35) + pebble * np.float32(0.25) - crease * np.float32(0.25), 0.0, 1.0)
        ht = pebble * np.float32(0.65) - crease * np.float32(0.55)
        return val.astype(np.float32), np.clip(ht, -1.0, 1.0).astype(np.float32), None, None

    if ltype == "emission":
        pmode = str(layer["pattern_mode"]).lower()
        if pmode == "screen_grid":
            gsc = np.float32(layer["grid_scale"])
            sl = np.float32(layer["scanlines"])
            u, v = local_norm[:, 0], local_norm[:, 1]
            gu = np.abs(np.sin(u * gsc * np.float32(math.pi)))
            gv = np.abs(np.sin(v * gsc * np.float32(math.pi)))
            grid = np.float32(1.0) - _smoothstep(0.0, 0.12, np.minimum(gu, gv))
            scan = np.float32(0.5) + np.float32(0.5) * np.sin(v * sl * np.float32(math.tau)) if sl > 0 else np.float32(0.5)
            rad = np.hypot(u - np.float32(0.5), v - np.float32(0.5))
            pulse = np.clip(np.float32(1.0) - rad * np.float32(1.4), 0.0, 1.0)
            val = np.clip(pulse * np.float32(0.55) + grid * np.float32(0.35) + scan * np.float32(0.15), 0.0, 1.0)
            return val.astype(np.float32), (grid * np.float32(0.25)).astype(np.float32), None, None
        if pmode == "bezel":
            border = 0.14
            du = np.minimum(local_norm[:, 0], np.float32(1.0) - local_norm[:, 0])
            dv = np.minimum(local_norm[:, 1], np.float32(1.0) - local_norm[:, 1])
            inset = _smoothstep(border * 0.5, border * 1.2, np.minimum(du, dv))
            return inset.astype(np.float32), (np.float32(0.5) - inset).astype(np.float32), None, None
        return np.ones(n, np.float32), np.zeros(n, np.float32), None, None

    if ltype == "transmission":
        val = fbm_3d(p_norm * np.float32(8.0), octaves=3, seed=seed + 241)
        return val.astype(np.float32), (val - np.float32(0.5)) * np.float32(0.4), None, None

    if ltype == "painted_surface":
        import studio_painted_surface

        prep = prepared_painted
        if prep is None:
            prep = studio_painted_surface.prepare_painted_surface(
                layer["image_path"],
                roughness_min=float(layer["roughness_min"]),
                roughness_max=float(layer["roughness_max"]),
                strict=True,
            )
        _, pos_d, nor_d, _ = _dir_frame(layer["direction"])
        rgb_lin, ht, rg = studio_painted_surface.sample_painted_surface_triplanar(
            prep,
            pos_d,
            nor_d,
            real_world_size_m=float(layer["real_world_size_m"]),
        )
        lum = rgb_lin[:, 0] * np.float32(0.2126) + rgb_lin[:, 1] * np.float32(0.7152) + rgb_lin[:, 2] * np.float32(0.0722)
        return np.clip(lum, 0.0, 1.0).astype(np.float32), ht, rgb_lin, rg

    raise ValueError(f"Unsupported layer type: {ltype!r}")


# ---------------------------------------------------------------------------
# Concept Region Measurements (Measurements ONLY — never auto-assigns stacks)
# ---------------------------------------------------------------------------

def robust_lit_color_from_region(
    rgb_u8: np.ndarray,
    mask: np.ndarray,
    *,
    border_erode_px: int = 2,
) -> str | None:
    """Extract a part's unshaded albedo colour from a concept/view region.

    Removes painted shadow shading and specular outliers by taking the median of the upper-middle
    luminance quantile (55th-86th percentile of interior pixels) rather than the raw mean.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return None
    eroded = m.copy()
    for _ in range(int(max(0, border_erode_px))):
        p = np.pad(eroded, 1, mode="constant", constant_values=False)
        nxt = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        if not nxt.any():
            break
        eroded = nxt
    pixels = np.asarray(rgb_u8[eroded], dtype=np.float32) / np.float32(255.0)
    if len(pixels) == 0:
        return None
    lin = srgb_to_linear(pixels)
    lum = lin[:, 0] * 0.2126 + lin[:, 1] * 0.7152 + lin[:, 2] * 0.0722
    if len(lum) >= 16:
        lo = float(np.percentile(lum, 55.0))
        hi = float(np.percentile(lum, 86.0))
        lit = (lum >= lo) & (lum <= max(hi, lo + 1e-4))
        sel = lin[lit] if lit.any() else lin
    else:
        sel = lin
    med_lin = np.median(sel, axis=0)
    return srgb_to_hex(linear_to_srgb(med_lin))


def _is_same_pigment_shading(lab_a: np.ndarray, lab_b: np.ndarray) -> bool:
    """Return True when two Lab colours are lighter/darker painted shading of the same pigment."""
    ca = math.hypot(float(lab_a[1]), float(lab_a[2]))
    cb = math.hypot(float(lab_b[1]), float(lab_b[2]))
    if ca < 10.0 and cb < 10.0:
        return True
    # Vivid pigment vs dark neutral (e.g. yellow vs black hazard stripe) are two distinct pigments
    if abs(ca - cb) >= 24.0 and min(ca, cb) < 12.0:
        return False
    ha = math.degrees(math.atan2(float(lab_a[2]), float(lab_a[1])))
    hb = math.degrees(math.atan2(float(lab_b[2]), float(lab_b[1])))
    hd = abs((ha - hb + 180.0) % 360.0 - 180.0)
    return hd < 18.0


def _orient_diff_deg(a_deg: float, b_deg: float) -> float:
    """Smallest angular difference between two undirected 180-deg orientations."""
    d = abs((float(a_deg) - float(b_deg)) % 180.0)
    return min(d, 180.0 - d)


def _largest_connected_component_info(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Return `(largest_cc_mask, largest_component_fraction)` using 8-connected components."""
    m = np.asarray(mask, dtype=bool)
    total = int(m.sum())
    if total == 0:
        return np.zeros_like(m, dtype=bool), 0.0
    h, w = m.shape
    ds = max(1, int(math.ceil(max(h, w) / 128.0)))
    if ds > 1:
        # Block-OR downsample for fast CC labeling on large crops
        sh = (h + ds - 1) // ds
        sw = (w + ds - 1) // ds
        pad_h = sh * ds - h
        pad_w = sw * ds - w
        mp = np.pad(m, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
        work = mp.reshape(sh, ds, sw, ds).any(axis=(1, 3))
    else:
        work = m
    wh, ww = work.shape
    labels = np.zeros((wh, ww), dtype=np.int32)
    cur_label = 0
    best_label = 0
    best_cnt = 0
    work_total = int(work.sum())
    ys, xs = np.where(work)
    for y0, x0 in zip(ys, xs):
        if labels[y0, x0] != 0:
            continue
        cur_label += 1
        stack = [(int(y0), int(x0))]
        labels[y0, x0] = cur_label
        cnt = 0
        while stack:
            cy, cx = stack.pop()
            cnt += 1
            y_lo = max(0, cy - 1)
            y_hi = min(wh, cy + 2)
            x_lo = max(0, cx - 1)
            x_hi = min(ww, cx + 2)
            for ny in range(y_lo, y_hi):
                for nx in range(x_lo, x_hi):
                    if work[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = cur_label
                        stack.append((ny, nx))
        if cnt > best_cnt:
            best_cnt = cnt
            best_label = cur_label
    if best_label == 0:
        return np.zeros_like(m, dtype=bool), 0.0
    best_work = labels == best_label
    if ds > 1:
        best_full = np.repeat(np.repeat(best_work, ds, axis=0), ds, axis=1)[:h, :w] & m
        frac = float(best_full.sum()) / float(total)
        return best_full, frac
    return best_work, float(best_cnt) / float(max(work_total, 1))


def _measure_mask_shape(
    mask: np.ndarray,
    *,
    max_coverage: float = 0.50,
    min_aspect: float = 3.2,
    min_component_fraction: float = 0.75,
) -> dict[str, Any]:
    """Classify masked region shape purely by coverage, connectivity, and elongation (never material type)."""
    m = np.asarray(mask, dtype=bool)
    mask_cov = float(m.mean()) if m.size > 0 else 0.0
    if int(m.sum()) < 16:
        return {
            "maskCoverage": round(mask_cov, 4),
            "aspectRatio": 1.0,
            "bboxAspect": 1.0,
            "longAxisDeg": None,
            "largestComponentFraction": 0.0,
            "isElongated": False,
            "singleElongatedFeature": False,
        }

    cc_mask, cc_frac = _largest_connected_component_info(m)
    use_m = cc_mask if (cc_frac >= 0.5 and int(cc_mask.sum()) >= 16) else m
    ys, xs = np.where(use_m)
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    pts_c = pts - pts.mean(axis=0)
    cov_mat = np.cov(pts_c.T) if len(pts_c) >= 3 else np.eye(2, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    ev_min = max(float(eigvals[0]), 1e-6)
    ev_max = max(float(eigvals[1]), ev_min)
    aspect_eig = math.sqrt(ev_max / ev_min)
    major_vec = eigvecs[:, 1]
    minor_vec = eigvecs[:, 0]
    proj_maj = pts_c @ major_vec
    proj_min = pts_c @ minor_vec
    len_maj = float(proj_maj.max() - proj_maj.min()) + 1.0
    len_min = float(proj_min.max() - proj_min.min()) + 1.0
    bbox_aspect = len_maj / max(len_min, 1.0)
    long_axis_deg = round(float(math.degrees(math.atan2(major_vec[1], major_vec[0])) % 180.0), 1) if aspect_eig >= 1.5 else None

    # Coverage + shape decide elongation: either low mask coverage in the crop box with elongated shape,
    # or a tightly-cropped thin bar (very high aspect ratio >= 4.0) with one dominant connected region.
    is_elongated = bool(
        cc_frac >= float(min_component_fraction)
        and aspect_eig >= float(min_aspect)
        and (mask_cov <= float(max_coverage) or aspect_eig >= max(float(min_aspect) + 0.8, 4.0))
    )
    return {
        "maskCoverage": round(mask_cov, 4),
        "aspectRatio": round(float(aspect_eig), 2),
        "bboxAspect": round(float(bbox_aspect), 2),
        "longAxisDeg": long_axis_deg,
        "largestComponentFraction": round(float(cc_frac), 3),
        "isElongated": is_elongated,
        "singleElongatedFeature": False,
    }


def measure_crop_appearance(
    rgb_u8: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    direction_confidence_min: float = 0.45,
    direction_anisotropy_min: float = 0.25,
    grid_orthogonal_peak_ratio_min: float = 0.35,
    single_feature_max_coverage: float = 0.50,
    single_feature_min_aspect: float = 3.2,
    single_feature_min_component_fraction: float = 0.75,
) -> dict[str, Any]:
    """Measure lit shadow-free colours, mask shape, and directional line structure in a masked concept/render crop."""
    arr = np.asarray(rgb_u8, dtype=np.float32) / np.float32(255.0)
    h, w = arr.shape[:2]
    m = np.ones((h, w), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    shape_info = _measure_mask_shape(
        m,
        max_coverage=single_feature_max_coverage,
        min_aspect=single_feature_min_aspect,
        min_component_fraction=single_feature_min_component_fraction,
    )
    if not m.any():
        return {
            "measuredHex": None,
            "dominantPalette": [],
            "shape": shape_info,
            "structure": {
                "hasStructure": False,
                "hasSurfaceDetail": False,
                "isGridLike": False,
                "singleFeature": False,
                "dominantDirectionDeg": None,
                "orientationDeg": None,
                "periodPx": None,
                "confidence": 0.0,
                "anisotropy": 0.0,
                "gradientStrength": 0.0,
                "orthogonalPeakRatio": 0.0,
            },
        }

    erode_px = 1 if min(h, w) >= 16 else 0
    lit_hex = robust_lit_color_from_region(np.asarray(rgb_u8, dtype=np.uint8), m, border_erode_px=erode_px)

    # Erode mask slightly so fringe pixels never leak into the lit palette
    col_m = m.copy()
    for _ in range(erode_px):
        p = np.pad(col_m, 1, mode="constant", constant_values=False)
        nxt = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        if not nxt.any():
            break
        col_m = nxt
    px_all = arr[col_m]
    lin_all = srgb_to_linear(px_all)
    lum_all = lin_all[:, 0] * 0.2126 + lin_all[:, 1] * 0.7152 + lin_all[:, 2] * 0.0722

    # Restrict colour palette extraction strictly to the lit, shadow-free, specular-free pixels
    # (30th-90th percentile linear luminance) and filter out same-hue light/shadow shading ramps
    # so monochrome shaded parts stay one clean lit colour while genuine multi-pigment patterns
    # (green/cream awning, yellow/charcoal hazard stripes) keep their distinct colours.
    palette = [lit_hex] if lit_hex else []
    if len(px_all) >= 24 and lit_hex:
        lo_l = float(np.percentile(lum_all, 30.0))
        hi_l = float(np.percentile(lum_all, 90.0))
        lit_sel = (lum_all >= lo_l) & (lum_all <= max(hi_l, lo_l + 1e-4))
        px_lit = px_all[lit_sel] if int(lit_sel.sum()) >= 16 else px_all
        lab_lit = srgb_to_lab(px_lit)
        order = np.argsort(lab_lit[:, 1] + lab_lit[:, 2])
        seeds_idx = [order[len(order) // 6], order[len(order) // 2], order[(5 * len(order)) // 6]]
        centers = lab_lit[seeds_idx].copy()
        sample_step = max(1, len(lab_lit) // 2000)
        lab_s = lab_lit[::sample_step]
        px_s = px_lit[::sample_step]
        for _ in range(8):
            d2 = np.sum((lab_s[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
            lbl = np.argmin(d2, axis=1)
            for k in range(3):
                sel = lbl == k
                if sel.any():
                    centers[k] = lab_s[sel].mean(axis=0)
        d2 = np.sum((lab_s[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        lbl = np.argmin(d2, axis=1)
        counts = [(int((lbl == k).sum()), k) for k in range(3)]
        counts.sort(reverse=True)
        lit_lab = srgb_to_lab(hex_to_srgb(lit_hex))
        dom_hexes = [lit_hex]
        dom_labs = [lit_lab]
        for cnt, k in counts:
            if cnt < max(8, int(round(len(lab_s) * 0.18))):
                continue
            med_rgb = np.median(px_s[lbl == k], axis=0)
            hx = srgb_to_hex(med_rgb)
            clab = srgb_to_lab(med_rgb)
            if all(
                (not _is_same_pigment_shading(clab, pl)) and float(np.linalg.norm(clab - pl)) >= 14.0
                for pl in dom_labs
            ):
                dom_hexes.append(hx)
                dom_labs.append(clab)
        palette = dom_hexes[:3]

    # Line-orientation histogram + structure tensor & 1D FFT period inside the masked region
    ys, xs = np.where(m)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = arr[y0:y1, x0:x1]
    sub_m = m[y0:y1, x0:x1]
    # Measure edges in perceptual sRGB luminance.
    y_sub = (sub[:, :, 0] * 0.2126 + sub[:, :, 1] * 0.7152 + sub[:, :, 2] * 0.0722).astype(np.float32)
    # Dilate interior values outward across mask boundary so silhouette edges never create fake gradients
    if not sub_m.all():
        import studio_bakes

        y_sub = studio_bakes.dilate_field(y_sub, sub_m, rounds=4)

    has_struct = False
    has_detail = False
    is_grid_like = False
    dom_deg: float | None = None
    orient_deg: float | None = None
    period_px: float | None = None
    aniso = 0.0
    conf = 0.0
    grad_strength = 0.0
    orth_ratio = 0.0
    if min(y_sub.shape) >= 24:
        # 2-round 8-connected erosion ensures silhouette boundaries never pollute interior line angles
        inner_m = sub_m.copy()
        for _ in range(2):
            p = np.pad(inner_m, 1, mode="constant", constant_values=False)
            nxt = (
                p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
                & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:]
            )
            if int(nxt.sum()) < 64:
                break
            inner_m = nxt
        if int(inner_m.sum()) >= 64:
            # Mild 1-2-1 smoothing suppresses pixel jitter while preserving plank gaps & stripe edges
            k1 = np.array([0.25, 0.5, 0.25], dtype=np.float32)
            y_sm = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 1, "edge"), k1, "valid"), 0, y_sub)
            y_sm = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 1, "edge"), k1, "valid"), 1, y_sm)
            gy, gx = np.gradient(y_sm)
            gxi = gx[inner_m]
            gyi = gy[inner_m]
            jxx = float((gxi * gxi).mean())
            jyy = float((gyi * gyi).mean())
            jxy = float((gxi * gyi).mean())
            tr = jxx + jyy + 1e-12
            lam_diff = math.hypot(jxx - jyy, 2.0 * jxy)
            aniso = lam_diff / tr
            grad_strength = math.sqrt(tr)

            # Strong-edge line-orientation histogram (72 bins = 2.5 deg) detects plank gaps and stripe edges
            # even when orthogonal trim or organic grain pulls overall tensor anisotropy down.
            mag = np.hypot(gxi, gyi)
            p95_grad = float(np.percentile(mag, 95.0))
            has_detail = bool(grad_strength >= 0.0020 or p95_grad >= 0.0075)
            thr = float(np.percentile(mag, 75.0))
            strong = mag >= max(thr, 1e-4)
            if int(strong.sum()) >= 16 and grad_strength >= 0.003:
                line_angles = (np.degrees(np.arctan2(gyi[strong], gxi[strong])) + 90.0) % 180.0
                wts = mag[strong] * mag[strong]
                nb = 72
                hist, _ = np.histogram(line_angles, bins=nb, range=(0.0, 180.0), weights=wts)
                kx = np.arange(-5, 6, dtype=np.float32)
                gk = np.exp(-0.5 * (kx / 2.0) ** 2)
                gk /= gk.sum()
                hpad = np.concatenate([hist[-5:], hist, hist[:5]])
                hs = np.convolve(hpad, gk, mode="valid")
                hs_sum = float(hs.sum())
                if hs_sum > 1e-12:
                    pk_i = int(np.argmax(hs))
                    lv, cv, rv = float(hs[(pk_i - 1) % nb]), float(hs[pk_i]), float(hs[(pk_i + 1) % nb])
                    denom = lv - 2.0 * cv + rv
                    off = 0.5 * (lv - rv) / denom if abs(denom) > 1e-12 else 0.0
                    pk_ang = ((pk_i + 0.5 + off) * (180.0 / nb)) % 180.0

                    ang_bins = (np.arange(nb, dtype=np.float32) + 0.5) * (180.0 / nb)
                    adiff = np.abs((ang_bins - pk_ang + 90.0) % 180.0 - 90.0)
                    odiff = np.abs((ang_bins - ((pk_ang + 90.0) % 180.0) + 90.0) % 180.0 - 90.0)
                    e_pk = float(hs[adiff <= 15.0].sum())
                    e_orth = float(hs[odiff <= 15.0].sum())
                    conc = e_pk / hs_sum
                    orth_ratio = e_orth / max(e_pk, 1e-12)
                    biaxial_share = (e_pk + e_orth) / hs_sum
                    # Orthogonal grid (e.g. armour panels / tiles): two strong perpendicular peaks, low uniaxial anisotropy
                    is_grid_like = bool(
                        aniso < float(direction_anisotropy_min)
                        and orth_ratio >= float(grid_orthogonal_peak_ratio_min)
                        and biaxial_share >= 0.55
                    )

                    if grad_strength >= 0.008:
                        dom_deg = round(float(pk_ang), 1)
                        peak_ratio = float(cv / (float(np.mean(hs)) + 1e-12))
                        c_conc = float(np.clip((conc - 1.0 / 6.0) / (0.55 - 1.0 / 6.0), 0.0, 1.0))
                        c_prom = float(np.clip((peak_ratio - 1.4) / (4.5 - 1.4), 0.0, 1.0))
                        conf = float(np.clip(0.6 * c_conc + 0.4 * c_prom, 0.0, 1.0))

                        has_struct = bool(
                            (not is_grid_like)
                            and grad_strength >= 0.012
                            and (conf >= float(direction_confidence_min) or aniso >= float(direction_anisotropy_min))
                        )
                        if has_struct or (not is_grid_like and conf >= 0.15):
                            orient_deg = dom_deg

                        # Estimate dominant spatial period perpendicular to dominant line direction
                        grad_rad = math.radians(pk_ang - 90.0)
                        ca, sa = math.cos(grad_rad), math.sin(grad_rad)
                        sh, sw = y_sub.shape
                        yy, xx = np.mgrid[0:sh, 0:sw]
                        proj = xx * ca + yy * sa
                        pmin, pmax = float(proj[inner_m].min()), float(proj[inner_m].max())
                        n_bins = int(max(16, min(256, round(pmax - pmin))))
                        if n_bins >= 16:
                            bins = np.clip(
                                np.rint((proj[inner_m] - pmin) / max(pmax - pmin, 1e-4) * (n_bins - 1)).astype(np.int32),
                                0,
                                n_bins - 1,
                            )
                            sums = np.bincount(bins, weights=y_sub[inner_m], minlength=n_bins)
                            cnts = np.bincount(bins, minlength=n_bins)
                            prof = np.where(cnts > 0, sums / np.maximum(cnts, 1), float(y_sub[inner_m].mean()))
                            prof = prof - prof.mean()
                            win = np.hanning(len(prof))
                            spec = np.abs(np.fft.rfft(prof * win)) ** 2
                            freqs = np.fft.rfftfreq(len(prof), d=(pmax - pmin) / max(n_bins - 1, 1))
                            min_bin = 2
                            if len(spec) > min_bin + 1:
                                pk = min_bin + int(np.argmax(spec[min_bin:]))
                                if freqs[pk] > 1e-4:
                                    period_px = round(float(1.0 / freqs[pk]), 2)

    # A single elongated feature (light strip, pipe, trim line) is decided purely by mask coverage & shape
    # (never material type), provided it does NOT carry a multi-pigment or transverse striped pattern across its bar.
    long_deg = shape_info.get("longAxisDeg")
    has_transverse_pattern = bool(
        len(palette) >= 2
        or (
            dom_deg is not None
            and long_deg is not None
            and conf >= float(direction_confidence_min)
            and _orient_diff_deg(dom_deg, long_deg) > 25.0
        )
    )
    single_elongated_feature = bool(shape_info["isElongated"] and not has_transverse_pattern)
    shape_info["singleElongatedFeature"] = single_elongated_feature
    if single_elongated_feature:
        period_px = None
        is_grid_like = False
        if long_deg is not None:
            dom_deg = long_deg
            orient_deg = long_deg

    return {
        "measuredHex": lit_hex,
        "dominantPalette": palette,
        "shape": shape_info,
        "structure": {
            "hasStructure": bool(has_struct),
            "hasSurfaceDetail": bool(has_detail),
            "isGridLike": bool(is_grid_like),
            "singleFeature": single_elongated_feature,
            "dominantDirectionDeg": dom_deg,
            "orientationDeg": orient_deg,
            "periodPx": period_px,
            "confidence": round(float(conf), 3),
            "anisotropy": round(float(aniso), 4),
            "gradientStrength": round(float(grad_strength), 5),
            "orthogonalPeakRatio": round(float(orth_ratio), 3),
        },
    }


def extract_concept_part_measurements(
    objects,
    sheet,
    *,
    crops_dir: str | Path | None = None,
    max_tris_per_obj: int = 8000,
) -> dict[str, dict[str, Any]]:
    """Measure each part's unshaded colours, brightness/saturation, structure, and save its concept crop."""
    if sheet is None:
        return {}
    views_order = ("front", "side", "back", "top")
    available = [v for v in views_order if v in getattr(sheet, "rgb", {}) and v in getattr(sheet, "masks", {})]
    if not available:
        return {}

    mesh_objs = [o for o in objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    if not mesh_objs:
        return {}

    view_axes = {
        "front": (0, 2, 1, -1.0),
        "back":  (0, 2, 1,  1.0),
        "side":  (1, 2, 0,  1.0),
        "top":   (0, 1, 2,  1.0),
    }

    part_tris: list[tuple[str, np.ndarray, np.ndarray]] = []
    for ob in mesh_objs:
        me = ob.data
        me.calc_loop_triangles()
        cnt = len(me.loop_triangles)
        if cnt == 0:
            continue
        verts = np.empty(cnt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", verts)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        w = np.asarray(ob.matrix_world, np.float32)
        wco = co.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]
        p3 = wco[verts].reshape(-1, 3, 3)
        if len(p3) > max_tris_per_obj:
            step = max(1, len(p3) // max_tris_per_obj)
            p3 = p3[::step]
        v0, v1, v2 = p3[:, 0], p3[:, 1], p3[:, 2]
        fn = np.cross(v1 - v0, v2 - v0)
        fn_len = np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-8)
        fn = fn / fn_len
        part_tris.append((ob.name, p3, fn))

    # Best-view visibility per part so we save a crisp crop from the view where the part is largest & unoccluded
    best_view: dict[str, tuple[int, str, np.ndarray, np.ndarray]] = {}
    for vname in available:
        rgb_img = np.asarray(sheet.rgb[vname], dtype=np.uint8)
        fg_mask = np.asarray(sheet.masks[vname], dtype=bool)
        vh, vw = fg_mask.shape
        ds = max(1, int(round(max(vh, vw) / 256.0)))
        sh_d = max(1, (vh + ds - 1) // ds)
        sw_d = max(1, (vw + ds - 1) // ds)
        depth_buf = np.full((sh_d, sw_d), -1e9, dtype=np.float32)
        owner_buf = np.full((sh_d, sw_d), -1, dtype=np.int32)

        ax_u, ax_v, ax_d, d_sign = view_axes[vname]
        for pid, (pname, p3, fn) in enumerate(part_tris):
            facing = (fn[:, ax_d] * d_sign) > 0.12
            if not facing.any():
                continue
            pts = np.concatenate([p3[facing].mean(axis=1), p3[facing].reshape(-1, 3)], axis=0)
            px, py = sheet.pixels(vname, pts[:, ax_u], pts[:, ax_v])
            ix = np.clip(np.rint(px / ds).astype(np.int32), 0, sw_d - 1)
            iy = np.clip(np.rint(py / ds).astype(np.int32), 0, sh_d - 1)
            dep = pts[:, ax_d] * np.float32(d_sign)
            order = np.argsort(dep)
            ix_s, iy_s, dep_s = ix[order], iy[order], dep[order]
            cur = depth_buf[iy_s, ix_s]
            better = dep_s > cur
            if better.any():
                depth_buf[iy_s[better], ix_s[better]] = dep_s[better]
                owner_buf[iy_s[better], ix_s[better]] = pid

        # Upsample owner mask cleanly back to view size
        owner_full = np.repeat(np.repeat(owner_buf, ds, axis=0), ds, axis=1)[:vh, :vw]
        for pid, (pname, _, _) in enumerate(part_tris):
            pm = (owner_full == pid) & fg_mask
            cnt = int(pm.sum())
            if cnt < 24:
                continue
            prev = best_view.get(pname)
            if prev is None or cnt > prev[0]:
                best_view[pname] = (cnt, vname, rgb_img, pm)

    out: dict[str, dict[str, Any]] = {}
    crops_path = Path(crops_dir) if crops_dir is not None else None
    if crops_path is not None:
        crops_path.mkdir(parents=True, exist_ok=True)

    for pname, (_, vname, rgb_img, pm) in best_view.items():
        if crops_path is not None:
            masked_rgba, _, sub_m = mask_concept_crop(rgb_img, pm, pad=6, crop_to_bbox=True)
            meas = measure_crop_appearance(masked_rgba[:, :, :3], sub_m)
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", pname)
            cp = crops_path / f"{safe}.png"
            cp.write_bytes(encode_png_rgba(masked_rgba))
            mp = crops_path / f"{safe}_mask.png"
            m3 = np.repeat((sub_m.astype(np.uint8) * 255)[:, :, None], 3, axis=-1)
            mp.write_bytes(encode_png_rgb(m3))
            meas["conceptCropPath"] = str(cp)
            meas["conceptCropMaskPath"] = str(mp)
        else:
            meas = measure_crop_appearance(rgb_img, pm)
        meas["sourceView"] = vname
        meas["visiblePixels"] = int(pm.sum())
        out[pname] = meas
    return out


def extract_concept_part_colors(objects, sheet, *, max_tris_per_obj: int = 8000) -> dict[str, str]:
    """Pure measurement helper returning `{part_name: lit_median_hex}` from turnaround views."""
    meas = extract_concept_part_measurements(objects, sheet, max_tris_per_obj=max_tris_per_obj)
    return {k: v["measuredHex"] for k, v in meas.items() if v.get("measuredHex")}


# ---------------------------------------------------------------------------
# Stage 4: Evaluate Authored Layered Material Stack onto Mesh UV Atlas
# ---------------------------------------------------------------------------

def _blend_linear_rgb(dst: np.ndarray, src: np.ndarray, alpha: np.ndarray, mode: str) -> np.ndarray:
    a = alpha[:, None]
    m = str(mode or "normal").lower()
    if m == "multiply":
        blended = dst * src
    elif m == "screen":
        blended = np.float32(1.0) - (np.float32(1.0) - dst) * (np.float32(1.0) - src)
    elif m == "add":
        blended = dst + src
    elif m == "overlay":
        blended = np.where(
            dst < np.float32(0.5),
            np.float32(2.0) * dst * src,
            np.float32(1.0) - np.float32(2.0) * (np.float32(1.0) - dst) * (np.float32(1.0) - src),
        )
    else:
        blended = src
    return np.clip(dst * (np.float32(1.0) - a) + blended * a, 0.0, 1.0).astype(np.float32)


def blend_normals_rnm(base_n01: np.ndarray, detail_n01: np.ndarray) -> np.ndarray:
    """Reoriented Normal Mapping (RNM) combining two [0, 1] tangent-space normal maps."""
    t = base_n01.astype(np.float32) * np.float32(2.0) - np.array([1.0, 1.0, 0.0], dtype=np.float32)
    u = detail_n01.astype(np.float32) * np.array([-2.0, -2.0, 2.0], dtype=np.float32) + np.array([1.0, 1.0, -1.0], dtype=np.float32)
    dot_tu = np.sum(t * u, axis=-1, keepdims=True)
    r = t * (dot_tu / np.maximum(t[..., 2:3], np.float32(1e-5))) - u
    r[..., 2] = np.maximum(r[..., 2], np.float32(0.05))
    r /= np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), np.float32(1e-8))
    return np.clip(r * np.float32(0.5) + np.float32(0.5), 0.0, 1.0).astype(np.float32)


def _eval_part_height_only(
    layers: list[dict[str, Any]],
    layer_masks: list[np.ndarray],
    painted_preps: dict[int, dict[str, Any]],
    pos_ws: np.ndarray,
    nor_ws: np.ndarray,
    axis_info: dict[str, Any],
    longest: float,
    part_seed: int,
) -> np.ndarray:
    """Evaluate combined scalar height field at shifted 3D world points for seamless finite-diff normals."""
    centroid = np.asarray(axis_info["centroid"], dtype=np.float32)
    basis = np.asarray(axis_info["axes"], dtype=np.float32)
    lmin = np.asarray(axis_info["local_min"], dtype=np.float32)
    lspan = np.maximum(np.asarray(axis_info["local_span"], dtype=np.float32), np.float32(1e-4))
    pos_local = (pos_ws - centroid) @ basis.T
    nor_local = nor_ws @ basis.T
    local_norm = np.clip((pos_local - lmin) / lspan, 0.0, 1.0)

    h_acc = np.zeros(len(pos_ws), dtype=np.float32)
    for li, (layer, lmask) in enumerate(zip(layers, layer_masks)):
        strength = float(layer.get("height_strength", 0.0))
        if abs(strength) < 1e-5 or not (lmask > 1e-5).any():
            continue
        _, ht, _, _ = _eval_layer_pattern_and_height(
            layer, pos_ws, nor_ws, pos_local, nor_local, local_norm, axis_info, longest,
            seed=part_seed + li * 37,
            prepared_painted=painted_preps.get(li),
        )
        h_acc += ht * np.float32(strength) * lmask
    return h_acc


def generate_maps(
    bakes: dict[str, Any],
    material_plan: dict[str, dict[str, Any]],
    *,
    part_key_by_slot: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Stage 4: Generate full-resolution PBR UV maps on the mesh from Stage 2 bakes & explicit Stage 3 plan.

    Strictly validates the authored plan and requires every part present in `bakes` to have an
    explicit authored material (raises `MissingAuthoredMaterialsError` otherwise; zero fallback).
    """
    import studio_bakes

    covered = np.asarray(bakes["covered"], dtype=bool)
    h, w = covered.shape
    pad_px = int(bakes.get("pad_px") or studio_bakes.bake_padding_px(max(h, w)))
    longest = float(bakes.get("longest", 1.0))
    bbox_min = np.asarray(bakes["bbox_min"], dtype=np.float32)
    bbox_max = np.asarray(bakes["bbox_max"], dtype=np.float32)
    part_names: list[str] = list(bakes.get("part_names") or [])
    part_axes: dict[int, dict[str, Any]] = bakes.get("part_axes") or {}
    part_id_map = bakes["part_id"]
    slot_id_map = bakes.get("slot_id", part_id_map)
    proximity_maps: dict[str, np.ndarray] = bakes.get("material_proximity") or {}

    unique_pids = [int(x) for x in np.unique(part_id_map[covered]) if int(x) >= 0]
    required_keys: list[str] = []
    for pid in unique_pids:
        pname = part_names[pid] if 0 <= pid < len(part_names) else f"Part_{pid}"
        pmask_all = covered & (part_id_map == pid)
        slots_in_part = [int(x) for x in np.unique(slot_id_map[pmask_all]) if int(x) >= 0] or [0]
        if len(slots_in_part) > 1 and part_key_by_slot:
            for sid in slots_in_part:
                sk = part_key_by_slot.get(sid)
                required_keys.append(f"{pname}:{sk}" if sk else pname)
        else:
            required_keys.append(pname)

    validated_plan = validate_authored_plan(material_plan, required_parts=required_keys)

    base_lin = np.zeros((h, w, 3), dtype=np.float32)
    rough_map = np.full((h, w), 0.5, dtype=np.float32)
    metal_map = np.zeros((h, w), dtype=np.float32)
    ao_map = np.clip(bakes["ao"].astype(np.float32), 0.0, 1.0).copy()
    emis_lin = np.zeros((h, w, 3), dtype=np.float32)
    trans_map = np.zeros((h, w), dtype=np.float32)
    vol_thick_map = np.zeros((h, w), dtype=np.float32)
    proc_norm = np.zeros((h, w, 3), dtype=np.float32)
    proc_norm[:, :, 0] = 0.5
    proc_norm[:, :, 1] = 0.5
    proc_norm[:, :, 2] = 1.0
    written = np.zeros((h, w), dtype=bool)

    uses_emission = False
    uses_transmission = False
    uses_volume = False
    ior_acc: list[float] = []
    atten_colors: list[np.ndarray] = []
    atten_dists: list[float] = []
    per_part_meta: dict[str, dict[str, Any]] = {}
    per_slot_meta: dict[str, dict[str, Any]] = {}

    eps = np.float32(np.clip(0.0014 * longest, 0.0003, 0.0045))
    height_scale = np.float32(np.clip(0.0085 * longest, 0.0016, 0.022))

    for pid in unique_pids:
        pname = part_names[pid] if 0 <= pid < len(part_names) else f"Part_{pid}"
        pmask_all = covered & (part_id_map == pid)
        if not pmask_all.any():
            continue

        slots_in_part = [int(x) for x in np.unique(slot_id_map[pmask_all]) if int(x) >= 0] or [0]
        multi_slot = len(slots_in_part) > 1
        for sid in slots_in_part:
            # Resolve the domain once. All PBR channels read/write the same sparse pixels.
            mask = np.nonzero(pmask_all & (slot_id_map == sid))
            if not mask[0].size:
                continue

            slot_key = (part_key_by_slot or {}).get(sid)
            if slot_key and f"{pname}:{slot_key}" in validated_plan:
                plan_key = f"{pname}:{slot_key}"
            elif pname in validated_plan:
                plan_key = pname
            else:
                raise MissingAuthoredMaterialsError([f"{pname}:{slot_key}" if slot_key else pname])

            entry = validated_plan[plan_key]
            layers = entry["layers"]
            axis_info = part_axes.get(pid) or {
                "name": pname,
                "centroid": [0.0, 0.0, 0.0],
                "axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "local_min": [-0.5, -0.5, -0.5],
                "local_max": [0.5, 0.5, 0.5],
                "local_span": [1.0, 1.0, 1.0],
            }

            pos = bakes["position_ws"][mask]
            nor = bakes["normal_ws"][mask]
            tan = bakes["tangent_ws"][mask]
            bit = bakes["bitangent_ws"][mask]
            ao_v = bakes["ao"][mask]
            curv_v = bakes["curvature"][mask]
            thk_v = bakes["thickness"][mask]
            prox_v = {k: arr[mask] for k, arr in proximity_maps.items()}

            centroid = np.asarray(axis_info["centroid"], dtype=np.float32)
            basis = np.asarray(axis_info["axes"], dtype=np.float32)
            lmin = np.asarray(axis_info["local_min"], dtype=np.float32)
            lspan = np.maximum(np.asarray(axis_info["local_span"], dtype=np.float32), np.float32(1e-4))
            pos_local = (pos - centroid) @ basis.T
            nor_local = nor @ basis.T
            local_norm = np.clip((pos_local - lmin) / lspan, 0.0, 1.0)

            n_px = len(pos)
            c_acc = np.zeros((n_px, 3), dtype=np.float32)
            r_acc = np.full(n_px, 0.5, dtype=np.float32)
            m_acc = np.zeros(n_px, dtype=np.float32)
            e_acc = np.zeros((n_px, 3), dtype=np.float32)
            t_acc = np.zeros(n_px, dtype=np.float32)
            vt_acc = np.zeros(n_px, dtype=np.float32)
            h_acc = np.zeros(n_px, dtype=np.float32)
            has_height = False
            part_uses_emis = False
            part_uses_trans = False
            part_uses_vol = False
            part_ior = part_atten_col = part_atten_dist = None

            # Names, tags and colour edits must not move texture features.
            part_seed = entry.get("seed", 0)
            layer_masks: list[np.ndarray] = []
            painted_preps: dict[int, dict[str, Any]] = {}
            painted_diagnostics: list[dict[str, Any]] = []

            for li, layer in enumerate(layers):
                opacity = float(layer["opacity"])
                if opacity <= 1e-5:
                    layer_masks.append(np.zeros(n_px, dtype=np.float32))
                    continue
                lmask = evaluate_mask(
                    layer["mask"],
                    pos_ws=pos,
                    nor_ws=nor,
                    ao=ao_v,
                    curvature=curv_v,
                    thickness=thk_v,
                    local_norm=local_norm,
                    part_name=pname,
                    part_id_val=pid,
                    bbox_min=bbox_min,
                    bbox_max=bbox_max,
                    longest=longest,
                    proximity=prox_v,
                ) * np.float32(opacity)
                layer_masks.append(lmask)
                if not (lmask > 1e-5).any():
                    continue

                ltype = layer["type"]
                if ltype == "painted_surface":
                    import studio_painted_surface

                    prep = studio_painted_surface.prepare_painted_surface(
                        layer["image_path"],
                        roughness_min=float(layer["roughness_min"]),
                        roughness_max=float(layer["roughness_max"]),
                        strict=True,
                    )
                    painted_preps[li] = prep
                    painted_diagnostics.append({
                        "layerIndex": li,
                        "imagePath": layer["image_path"],
                        "gradientBefore": prep["gradientBefore"],
                        "gradientAfter": prep["gradientAfter"],
                        "tilingBefore": prep["tilingBefore"],
                        "tilingAfter": prep["tilingAfter"],
                    })

                pval, hval, painted_rgb, painted_rough = _eval_layer_pattern_and_height(
                    layer, pos, nor, pos_local, nor_local, local_norm, axis_info, longest,
                    seed=part_seed + li * 37,
                    prepared_painted=painted_preps.get(li),
                )

                # Break up edge wear & crevice dirt masks organically using their own 3D patterns
                # so wear/grime forms crisp localized chips & streaks instead of airbrushed fog.
                if ltype == "wear" and li > 0:
                    w_var = float(layer.get("variation", 0.0))
                    if w_var > 1e-4:
                        breakup = np.float32(1.0 - 0.65 * w_var) + np.float32(0.65 * w_var) * np.clip(pval, 0.0, 1.0)
                        lmask = lmask * breakup
                        layer_masks[-1] = lmask

                # Colour channel (evaluated strictly in linear RGB)
                if ltype == "painted_surface" and painted_rgb is not None:
                    src_col = painted_rgb
                elif ltype == "transmission":
                    # Universal Beer-Lambert optical depth absorption: thin regions preserve surface tint,
                    # thick interior volume smoothly absorbs toward the authored attenuation_color.
                    col_a = srgb_to_linear(hex_to_srgb(layer["color"]))
                    att_col = srgb_to_linear(hex_to_srgb(layer["attenuation_color"]))
                    tsc = float(layer["thickness_scale"])
                    adist = max(float(layer["attenuation_distance"]), 0.05)
                    if tsc > 1e-4:
                        tau = np.clip(thk_v * np.float32(tsc / adist), 0.0, 4.0)
                        trans_f = np.exp(-tau * np.float32(0.55)).astype(np.float32)
                        depth_col = col_a[None, :] * trans_f[:, None] + att_col[None, :] * (np.float32(1.0) - trans_f[:, None])
                    else:
                        depth_col = np.broadcast_to(col_a, (n_px, 3)).astype(np.float32).copy()
                    var = float(layer.get("variation", 0.0))
                    mod = np.float32(1.0) + (pval - np.float32(0.5)) * np.float32(var * 1.4)
                    src_col = np.clip(depth_col * mod[:, None], 0.0, 1.0)
                elif ltype in ("stripes", "masonry"):
                    col_a = srgb_to_linear(hex_to_srgb(layer["color"]))
                    col_b = srgb_to_linear(hex_to_srgb(layer["secondary_color"]))
                    src_col = _mix_two_tone(col_a, col_b, pval, float(layer["variation"]), direct=True)
                    var = float(layer["variation"])
                    if var > 0.0:
                        jitter = (fbm_3d(pos / np.float32(max(longest, 1e-4)) * np.float32(12.0), octaves=2, seed=part_seed + li * 19) - np.float32(0.5)) * np.float32(var * 2.0)
                        src_col = np.clip(src_col * (np.float32(1.0) + jitter[:, None]), 0.0, 1.0)
                elif "secondary_color" in layer:
                    col_a = srgb_to_linear(hex_to_srgb(layer["color"]))
                    col_b = srgb_to_linear(hex_to_srgb(layer["secondary_color"]))
                    src_col = _mix_two_tone(col_a, col_b, pval, float(layer["variation"]), direct=False)
                elif ltype == "emission":
                    col_a = srgb_to_linear(hex_to_srgb(layer["color"]))
                    if layer["pattern_mode"] == "screen_grid":
                        dark_bg = np.clip(col_a * np.float32(0.08), 0.0, 1.0)
                        src_col = dark_bg[None, :] * (np.float32(1.0) - pval[:, None]) + col_a[None, :] * pval[:, None]
                    else:
                        src_col = np.broadcast_to(col_a, (n_px, 3)).astype(np.float32).copy()
                else:
                    col_a = srgb_to_linear(hex_to_srgb(layer["color"]))
                    var = float(layer.get("variation", 0.0))
                    mod = np.float32(1.0) + (pval - np.float32(0.5)) * np.float32(var * 2.0)
                    src_col = np.clip(col_a[None, :] * mod[:, None], 0.0, 1.0)

                if li == 0 and layer["blend"] == "normal":
                    c_acc = src_col * lmask[:, None]
                else:
                    c_acc = _blend_linear_rgb(c_acc, src_col, lmask, layer["blend"])

                # Roughness channel
                if ltype == "painted_surface" and painted_rough is not None:
                    r_layer = painted_rough
                else:
                    rval = float(layer["roughness"])
                    rvar = float(layer.get("roughness_variation", 0.0))
                    # With signed relief, vary roughness against the raised
                    # and recessed portions. Flat patterns use their scalar field.
                    relief = float(layer["height_strength"])
                    delta = -np.sign(np.float32(relief)) * hval if relief else 2 * pval - 1
                    r_layer = np.clip(np.float32(rval) + np.clip(delta, -1, 1) * np.float32(rvar), 0, 1)
                r_acc = r_acc * (np.float32(1.0) - lmask) + r_layer * lmask

                # Metallic channel
                mval = float(layer["metallic"])
                m_layer = np.full(n_px, mval, dtype=np.float32)
                m_acc = m_acc * (np.float32(1.0) - lmask) + m_layer * lmask

                # Height channel
                hs = float(layer["height_strength"])
                if abs(hs) > 1e-5:
                    h_acc += hval * np.float32(hs) * lmask
                    has_height = True

                # Emission channel
                if ltype == "emission" and float(layer["strength"]) > 1e-5:
                    ecol = srgb_to_linear(hex_to_srgb(layer["color"]))
                    estrength = float(layer["strength"])
                    if layer["pattern_mode"] == "screen_grid":
                        emod = np.float32(0.05) + np.float32(0.95) * np.power(np.clip(pval, 0.0, 1.0), np.float32(1.5))
                        e_layer = ecol[None, :] * np.float32(estrength) * emod[:, None]
                    elif layer["pattern_mode"] == "bezel":
                        e_layer = ecol[None, :] * np.float32(estrength) * pval[:, None]
                    else:
                        # Subtle optical housing depth: occluded rims slightly dimmer than exposed emissive core
                        edge_dist = np.minimum(
                            np.minimum(local_norm[:, 0], np.float32(1.0) - local_norm[:, 0]),
                            np.minimum(local_norm[:, 1], np.float32(1.0) - local_norm[:, 1]),
                        )
                        core_w = np.float32(0.86) + np.float32(0.14) * _smoothstep(0.0, 0.18, edge_dist)
                        ao_w = np.float32(0.80) + np.float32(0.20) * np.clip(ao_v, 0.0, 1.0)
                        e_layer = ecol[None, :] * np.float32(estrength) * (core_w * ao_w)[:, None]
                    e_acc = e_acc * (np.float32(1.0) - lmask[:, None]) + e_layer * lmask[:, None]
                    part_uses_emis = True
                    uses_emission = True
                elif li > 0 and part_uses_emis and ltype != "emission":
                    # Opaque non-emissive layer on top masks underlying glow
                    if layer["blend"] == "normal":
                        e_acc = e_acc * (np.float32(1.0) - lmask[:, None])

                # Transmission & volume channels
                if ltype == "transmission":
                    tw = float(layer["transmission"])
                    if tw > 1e-4 or part_uses_trans:
                        t_acc = t_acc * (np.float32(1.0) - lmask) + np.float32(tw) * lmask
                        if tw > 1e-4:
                            part_uses_trans = True
                            uses_transmission = True
                            part_ior = float(layer["ior"])
                    tsc = float(layer["thickness_scale"])
                    if tsc > 1e-4:
                        vt_acc = np.clip(thk_v * np.float32(tsc), 0.0, 1.0)
                        part_uses_vol = True
                        uses_volume = True
                        part_atten_col = srgb_to_linear(hex_to_srgb(layer["attenuation_color"]))
                        part_atten_dist = float(layer["attenuation_distance"])
                elif part_uses_trans and ltype != "emission" and layer["blend"] == "normal":
                    # Normal compositing attenuates the underlying transmission by coverage.
                    t_acc = t_acc * (np.float32(1.0) - lmask * np.float32(0.85))

            if has_height:
                h_t = _eval_part_height_only(layers, layer_masks, painted_preps, pos + tan * eps, nor, axis_info, longest, part_seed)
                h_b = _eval_part_height_only(layers, layer_masks, painted_preps, pos + bit * eps, nor, axis_info, longest, part_seed)
                dh_dt = (h_t - h_acc) / eps * height_scale
                dh_db = (h_b - h_acc) / eps * height_scale
                nx = np.clip(-dh_dt, -2.5, 2.5)
                ny = np.clip(-dh_db, -2.5, 2.5)
                nz = np.ones_like(nx)
                nvec = np.stack([nx, ny, nz], axis=-1)
                nvec /= np.maximum(np.linalg.norm(nvec, axis=-1, keepdims=True), np.float32(1e-8))
                proc_norm[mask] = np.clip(nvec * np.float32(0.5) + np.float32(0.5), 0.0, 1.0)

            base_lin[mask] = np.clip(c_acc, 0.0, 1.0)
            rough_map[mask] = np.clip(r_acc, 0.03, 0.98)
            metal_map[mask] = np.clip(m_acc, 0.0, 1.0)
            emis_lin[mask] = np.maximum(e_acc, 0.0)
            trans_map[mask] = np.clip(t_acc, 0.0, 1.0)
            vol_thick_map[mask] = np.clip(vt_acc, 0.0, 1.0)
            written[mask] = True

            if part_uses_trans:
                ior_acc.append(part_ior)
            if part_uses_vol:
                atten_colors.append(part_atten_col)
                atten_dists.append(part_atten_dist)

            # Collect authored colours summary for light check
            authored_colors = [lyr["color"] for lyr in layers if "color" in lyr]
            if not authored_colors and layers and layers[0]["type"] == "painted_surface":
                med_srgb = np.median(linear_to_srgb(base_lin[mask]), axis=0)
                authored_colors = [srgb_to_hex(med_srgb)]

            meta_rec = {
                "part": pname,
                "slot": slot_key,
                "layerTypes": [lyr["type"] for lyr in layers],
                "layerCount": len(layers),
                "authoredColors": authored_colors[:3],
                "tags": entry.get("tags") or [],
                "usesEmission": part_uses_emis,
                "usesTransmission": part_uses_trans,
                "usesVolume": part_uses_vol,
                "ior": part_ior if part_uses_trans else 1.5,
                "attenuationColorLinear": [float(x) for x in part_atten_col] if part_uses_vol else None,
                "attenuationDistance": part_atten_dist if part_uses_vol else None,
                "paintedSurfaces": painted_diagnostics,
                "texels": int(mask[0].size),
            }
            if multi_slot and slot_key:
                per_part_meta[f"{pname}:{slot_key}"] = meta_rec
            else:
                per_part_meta[pname] = meta_rec
            if slot_key:
                per_slot_meta[slot_key] = meta_rec

    baked_norm = bakes["tangent_normal"].astype(np.float32)
    final_norm = blend_normals_rnm(baked_norm, proc_norm)
    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)
    final_norm[~covered] = flat_n

    unset_texels = int((covered & (~written)).sum())
    if unset_texels > 0:
        raise RuntimeError(f"Stage 4 coverage failure: {unset_texels} covered UV texels were not written")

    pad = studio_bakes.uv_padding(covered, pad_px)
    base_lin_dil = np.clip(pad(base_lin), 0.0, 1.0)
    rough_dil = np.clip(pad(rough_map), 0.03, 0.98)
    metal_dil = np.clip(pad(metal_map), 0.0, 1.0)
    ao_dil = np.clip(pad(ao_map), 0.0, 1.0)
    norm_dil = np.clip(pad(final_norm), 0.0, 1.0)
    nv = norm_dil * 2.0 - 1.0
    nv[:, :, 2] = np.maximum(nv[:, :, 2], 0.05)
    nv /= np.maximum(np.linalg.norm(nv, axis=-1, keepdims=True), 1e-8)
    norm_dil = np.clip(nv * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)

    emissive_strength = float(emis_lin[covered].max()) if (uses_emission and covered.any()) else 0.0
    if uses_emission and emissive_strength > 1e-4:
        emis_norm_lin = np.clip(emis_lin / np.float32(emissive_strength), 0.0, 1.0)
        emis_norm_dil = np.clip(pad(emis_norm_lin), 0.0, 1.0)
        emis_srgb = linear_to_srgb(emis_norm_dil)
    else:
        uses_emission = False
        emissive_strength = 0.0
        emis_norm_dil = np.zeros((h, w, 3), dtype=np.float32)
        emis_srgb = np.zeros((h, w, 3), dtype=np.float32)

    trans_dil = np.clip(pad(trans_map), 0.0, 1.0) if uses_transmission else None
    thick_dil = np.clip(pad(vol_thick_map), 0.0, 1.0) if uses_volume else None

    return {
        "size": h,
        "covered": covered,
        "base_color_linear": base_lin_dil,
        "base_color_srgb": linear_to_srgb(base_lin_dil),
        "normal": norm_dil,
        "roughness": rough_dil,
        "metallic": metal_dil,
        "ao": ao_dil,
        "emission_linear": emis_norm_dil,
        "emission_srgb": emis_srgb,
        "emissive_strength": round(emissive_strength, 4),
        "transmission": trans_dil,
        "thickness": thick_dil,
        "uses_emission": uses_emission,
        "uses_transmission": uses_transmission,
        "uses_volume": uses_volume,
        "ior": float(np.mean(ior_acc)) if ior_acc else 1.5,
        "attenuation_color_linear": [float(x) for x in np.mean(atten_colors, axis=0)] if atten_colors else None,
        "attenuation_distance": float(np.mean(atten_dists)) if atten_dists else 0.5,
        "parts": per_part_meta,
        "slots": per_slot_meta,
        "coverage_check": {
            "coveredTexels": int(covered.sum()),
            "writtenTexels": int(written.sum()),
            "unsetTexels": unset_texels,
            "passed": unset_texels == 0,
        },
    }


# ---------------------------------------------------------------------------
# Compact PNG encoding & Blender glTF 2.0 material wiring (Stage 4 -> Stage 5)
# ---------------------------------------------------------------------------

def encode_png_rgb(rgb_u8: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 array to a valid RGB PNG using stdlib zlib (zero external deps)."""
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 array, got {arr.shape}")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr.reshape(h, w * 3)
    idat = zlib.compress(raw.tobytes(), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def encode_png_rgba(rgba_u8: np.ndarray) -> bytes:
    """Encode an (H, W, 4) uint8 array to a valid RGBA PNG using stdlib zlib (zero external deps)."""
    arr = np.ascontiguousarray(rgba_u8, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 4:
        raise ValueError(f"Expected (H, W, 4) uint8 array, got {arr.shape}")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    raw = np.empty((h, w * 4 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr.reshape(h, w * 4)
    idat = zlib.compress(raw.tobytes(), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def mask_concept_crop(
    rgb_u8: np.ndarray,
    mask: np.ndarray,
    *,
    bg_rgb: tuple[int, int, int] = (24, 26, 30),
    pad: int = 4,
    crop_to_bbox: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mask a concept crop to the part's own region, clearing surroundings in RGB and alpha.

    Returns `(masked_rgba_u8, masked_rgb_u8, sub_mask_bool)`.
    Outside the part region, RGB is filled with neutral dark `bg_rgb` (for viewers that ignore alpha)
    and alpha is set to 0 (so RGBA-aware checkers and sheets recover the exact part mask).
    """
    arr = np.asarray(rgb_u8, dtype=np.uint8)[:, :, :3]
    m = np.asarray(mask, dtype=bool)
    if m.shape != arr.shape[:2]:
        raise ValueError(f"mask shape {m.shape} does not match image shape {arr.shape[:2]}")
    if crop_to_bbox and m.any():
        ys, xs = np.where(m)
        y0 = max(0, int(ys.min()) - int(pad))
        y1 = min(arr.shape[0], int(ys.max()) + int(pad) + 1)
        x0 = max(0, int(xs.min()) - int(pad))
        x1 = min(arr.shape[1], int(xs.max()) + int(pad) + 1)
        arr = arr[y0:y1, x0:x1]
        m = m[y0:y1, x0:x1]
    bg = np.asarray(bg_rgb, dtype=np.uint8).reshape(1, 1, 3)
    masked_rgb = np.where(m[:, :, None], arr, bg).astype(np.uint8)
    alpha = (m.astype(np.uint8) * np.uint8(255))[:, :, None]
    masked_rgba = np.concatenate([masked_rgb, alpha], axis=-1)
    return masked_rgba, masked_rgb, m.copy()


def quantize_u8_dithered(arr01: np.ndarray, *, preserve_flat_normal: bool = False) -> np.ndarray:
    """Quantize float [0, 1] array to uint8 with subtle deterministic R2-style triangular dither."""
    h, w = arr01.shape[:2]
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    n1 = np.mod(x * np.float32(0.75487766) + y * np.float32(0.56984029), np.float32(1.0))
    n2 = np.mod(x * np.float32(0.41421356) + y * np.float32(0.73205081), np.float32(1.0))
    dither = (n1 + n2 - np.float32(1.0)) * np.float32(0.5)
    if arr01.ndim == 3:
        dither = dither[:, :, None]
    scaled = np.clip(arr01, 0.0, 1.0) * np.float32(255.0)
    if preserve_flat_normal and arr01.ndim == 3 and arr01.shape[2] == 3:
        is_flat = (np.abs(arr01[:, :, 0] - 0.5) < 1e-3) & (np.abs(arr01[:, :, 1] - 0.5) < 1e-3) & (arr01[:, :, 2] > 0.995)
        out = np.clip(np.rint(scaled + dither), 0, 255).astype(np.uint8)
        out[is_flat] = (128, 128, 255)
        return out
    return np.clip(np.rint(scaled + dither), 0, 255).astype(np.uint8)


def _pack_blender_image(name: str, rgb_u8: np.ndarray, *, srgb: bool) -> Any:
    """Create a packed Blender Image datablock from a top-down (H, W, 3) uint8 array."""
    png_bytes = encode_png_rgb(rgb_u8[::-1, :, :])
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(png_bytes)
        tmp_path = Path(tf.name)
    try:
        im = bpy.data.images.load(str(tmp_path), check_existing=False)
        im.name = name
        im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
        im.pack()
        im.filepath = ""
        return im
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            pass


def _ensure_gltf_material_output_group():
    grp = bpy.data.node_groups.get("glTF Material Output")
    if grp is None:
        grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        grp.interface.new_socket(name="Thickness", in_out="INPUT", socket_type="NodeSocketFloat")
    else:
        names = {item.name for item in grp.interface.items_tree}
        if "Occlusion" not in names:
            grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        if "Thickness" not in names:
            grp.interface.new_socket(name="Thickness", in_out="INPUT", socket_type="NodeSocketFloat")
    return grp


def wire_generated_maps_in_blender(objects, maps: dict[str, Any], *, name_suffix: str = "") -> dict[str, Any]:
    """Attach generated Stage 4 maps to Blender Principled BSDF & glTF Material Output on `objects`."""
    if bpy is None:
        raise RuntimeError("wire_generated_maps_in_blender requires Blender (`bpy`)")

    bc_u8 = quantize_u8_dithered(maps["base_color_srgb"])
    orm_f = np.stack([maps["ao"], maps["roughness"], maps["metallic"]], axis=-1)
    orm_u8 = quantize_u8_dithered(orm_f)
    norm_u8 = quantize_u8_dithered(maps["normal"], preserve_flat_normal=True)

    bc_img = _pack_blender_image(f"Material_BaseColor{name_suffix}", bc_u8, srgb=True)
    orm_img = _pack_blender_image(f"Material_ORM{name_suffix}", orm_u8, srgb=False)
    norm_img = _pack_blender_image(f"Material_Normal{name_suffix}", norm_u8, srgb=False)

    emis_img = None
    if maps["uses_emission"]:
        emis_u8 = quantize_u8_dithered(maps["emission_srgb"])
        emis_img = _pack_blender_image(f"Material_Emission{name_suffix}", emis_u8, srgb=True)

    trans_img = None
    if maps["uses_transmission"] and maps["transmission"] is not None:
        t3 = np.repeat(maps["transmission"][:, :, None], 3, axis=-1)
        trans_img = _pack_blender_image(f"Material_Transmission{name_suffix}", quantize_u8_dithered(t3), srgb=False)

    thick_img = None
    if maps["uses_volume"] and maps["thickness"] is not None:
        k3 = np.repeat(maps["thickness"][:, :, None], 3, axis=-1)
        thick_img = _pack_blender_image(f"Material_Thickness{name_suffix}", quantize_u8_dithered(k3), srgb=False)

    gltf_grp = _ensure_gltf_material_output_group()
    slots_meta = maps.get("slots") or {}
    parts_meta = maps.get("parts") or {}

    # One source material can be shared by several nodes whose authored domains
    # differ. Split only
    # when the shader semantics differ. The image atlas remains shared.
    wired_domains = {}
    for ob in objects:
        if ob.type != "MESH":
            continue
        for index, mat in enumerate(ob.data.materials):
            if mat is None:
                continue
            slot = re.sub(r"_Set\d+$", "", mat.name)
            mmeta = (parts_meta.get(f"{ob.name}:{slot}") or parts_meta.get(ob.name)
                     or slots_meta.get(mat.name) or {})
            signature = tuple(str(mmeta.get(k)) for k in (
                "usesTransmission", "usesEmission", "usesVolume", "ior", "attenuationColorLinear", "attenuationDistance"
            ))
            domains = wired_domains.setdefault(mat.as_pointer(), {})
            if signature in domains:
                ob.data.materials[index] = domains[signature]
                continue
            if domains:
                mat = mat.copy()
                ob.data.materials[index] = mat
                mat["studio_source_slot"] = slot
            domains[signature] = mat
            mat.use_nodes = True
            nt = mat.node_tree
            nt.nodes.clear()

            out = nt.nodes.new("ShaderNodeOutputMaterial")
            out.location = (520, 0)
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.location = (180, 0)
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

            n_bc = nt.nodes.new("ShaderNodeTexImage")
            n_bc.label = "BaseColor"
            n_bc.image = bc_img
            n_bc.location = (-420, 300)
            nt.links.new(n_bc.outputs["Color"], bsdf.inputs["Base Color"])

            n_orm = nt.nodes.new("ShaderNodeTexImage")
            n_orm.label = "ORM"
            n_orm.image = orm_img
            n_orm.location = (-420, 40)
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            sep.location = (-120, 40)
            nt.links.new(n_orm.outputs["Color"], sep.inputs["Color"])
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

            gltf_node = nt.nodes.new("ShaderNodeGroup")
            gltf_node.node_tree = gltf_grp
            gltf_node.name = "glTF Material Output"
            gltf_node.location = (180, -340)
            nt.links.new(sep.outputs["Red"], gltf_node.inputs["Occlusion"])

            n_nm = nt.nodes.new("ShaderNodeTexImage")
            n_nm.label = "Normal"
            n_nm.image = norm_img
            n_nm.location = (-420, -240)
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.location = (-120, -240)
            nmap.inputs["Strength"].default_value = 1.0
            nt.links.new(n_nm.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

            mat_emis = bool(mmeta.get("usesEmission", False))
            mat_trans = bool(mmeta.get("usesTransmission", False))
            mat_vol = bool(mmeta.get("usesVolume", False))

            if emis_img is not None and mat_emis:
                n_em = nt.nodes.new("ShaderNodeTexImage")
                n_em.label = "Emission"
                n_em.image = emis_img
                n_em.location = (-420, -500)
                if "Emission Color" in bsdf.inputs:
                    nt.links.new(n_em.outputs["Color"], bsdf.inputs["Emission Color"])
                if "Emission Strength" in bsdf.inputs:
                    bsdf.inputs["Emission Strength"].default_value = float(maps["emissive_strength"])

            if trans_img is not None and mat_trans:
                n_tr = nt.nodes.new("ShaderNodeTexImage")
                n_tr.label = "Transmission"
                n_tr.image = trans_img
                n_tr.location = (-420, -740)
                if "Transmission Weight" in bsdf.inputs:
                    nt.links.new(n_tr.outputs["Color"], bsdf.inputs["Transmission Weight"])
                if "IOR" in bsdf.inputs:
                    bsdf.inputs["IOR"].default_value = float(mmeta.get("ior", maps["ior"]))

            if thick_img is not None and mat_vol:
                n_tk = nt.nodes.new("ShaderNodeTexImage")
                n_tk.label = "Thickness"
                n_tk.image = thick_img
                n_tk.location = (-420, -980)
                nt.links.new(n_tk.outputs["Color"], gltf_node.inputs["Thickness"])
                vol_abs = nt.nodes.new("ShaderNodeVolumeAbsorption")
                vol_abs.location = (180, -560)
                ac = mmeta.get("attenuationColorLinear") or maps.get("attenuation_color_linear")
                if ac is None:
                    raise ValueError("Volume requires an explicit attenuation color")
                ad = float(mmeta.get("attenuationDistance") or maps.get("attenuation_distance") or 0.5)
                vol_abs.inputs["Color"].default_value = (float(ac[0]), float(ac[1]), float(ac[2]), 1.0)
                vol_abs.inputs["Density"].default_value = float(1.0 / max(ad, 0.05))
                nt.links.new(vol_abs.outputs["Volume"], out.inputs["Volume"])

    return {
        "images": [
            name
            for name, present in (
                ("base_color", True),
                ("orm", True),
                ("normal", True),
                ("emission", emis_img is not None),
                ("transmission", trans_img is not None),
                ("thickness", thick_img is not None),
            )
            if present
        ],
        "emissiveStrength": maps["emissive_strength"],
        "usesTransmission": bool(maps["uses_transmission"]),
        "usesVolume": bool(maps["uses_volume"]),
        "coverage": maps["coverage_check"],
    }


def create_check_swatch_mesh(
    shape_spec: dict[str, Any] | None = None,
    *,
    name: str = "SwatchPart",
) -> Any:
    """Create a Blender verification swatch mesh matching the crop's own shape.

    For a single elongated feature (`shape == "bar"`), builds an elongated bevelled bar tilted to
    `longAxisDeg` in the front plane (facing -Y) so light strips, pipes, and trim lines render as
    one elongated bar rather than on a square panel. Otherwise builds a near-square bevelled panel.
    """
    if bpy is None:
        raise RuntimeError("create_check_swatch_mesh requires Blender (`bpy`)")

    spec = dict(shape_spec or {})
    mode = str(spec.get("shape") or "panel").strip().lower()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
    ob = bpy.context.active_object
    ob.name = name

    if mode == "bar":
        aspect = float(np.clip(float(spec.get("aspectRatio") or 6.0), 3.5, 8.0))
        long_deg = float(spec.get("longAxisDeg") if spec.get("longAxisDeg") is not None else 90.0)
        bar_len = 1.0
        bar_w = bar_len / aspect
        bar_d = min(bar_w * 0.85, 0.12)
        ob.scale = (bar_w, bar_d, bar_len)
        bpy.ops.object.transform_apply(scale=True)
        # Rotate around world Y (camera look axis) so front-plane image projection matches `longAxisDeg`
        # (90 deg = vertical along Z, 0 deg = horizontal along X, 80 deg = tilted top-left to bottom-right).
        ob.rotation_euler = (0.0, math.radians(long_deg - 90.0), 0.0)
        bpy.ops.object.transform_apply(rotation=True)
        bev_w = min(bar_w * 0.20, 0.022)
    else:
        ob.scale = (0.96, 0.24, 0.96)
        bpy.ops.object.transform_apply(scale=True)
        bev_w = 0.032

    mod = ob.modifiers.new("Bevel", "BEVEL")
    mod.width = bev_w
    mod.segments = 2
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier="Bevel")
    for p in ob.data.polygons:
        p.use_smooth = True
    m = bpy.data.materials.new(f"Mat_{name}")
    m.use_nodes = True
    ob.data.materials.append(m)
    return ob


def _required_part_keys_from_blender(objects) -> list[str]:
    """Return every part (or `Part:Material` when multi-material) that requires an authored material."""
    keys: list[str] = []
    for ob in objects:
        used_slots = [(mi, m) for mi, m in enumerate(ob.data.materials) if m is not None]
        if len(used_slots) <= 1:
            keys.append(ob.name)
        else:
            for _, mat in used_slots:
                keys.append(f"{ob.name}:{mat.name}")
    return keys


def measure_scene_parts(
    objects,
    *,
    sheet=None,
    crops_dir: str | Path | None = None,
    budget: dict[str, Any] | None = None,
    auto_unwrap: bool = True,
    crease_deg: float = 43.0,
    ao_samples: int = 6,
    thickness_samples: int = 4,
    bevel_samples: int = 2,
) -> dict[str, Any]:
    """Run Stage 1 + Stage 2 and compute per-part measurements (colours, size, AO/curvature/thickness,
    touching parts, concept crops) for the agent to author explicit materials from.
    """
    import studio_bakes

    mesh_objs = [o for o in objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    ready = studio_bakes.ready_check(
        mesh_objs, budget=budget, auto_unwrap=auto_unwrap, crease_deg=crease_deg, strict=True
    )
    touching = studio_bakes.compute_touching_parts(mesh_objs)
    concept_meas = extract_concept_part_measurements(mesh_objs, sheet, crops_dir=crops_dir) if sheet is not None else {}

    longest = float(ready["longestM"])
    bake_stats_all: dict[str, dict[str, Any]] = {}
    for tset in ready["textureSets"]:
        sz = min(int(tset["atlasSize"]), 512)
        bakes = studio_bakes.bake_geometry_maps(
            tset["allObjects"],
            size=sz,
            longest=longest,
            shared_copy_objects=tset["sharedCopyObjects"],
            all_scene_objects=mesh_objs,
            ao_samples=ao_samples,
            thickness_samples=thickness_samples,
            bevel_samples=bevel_samples,
        )
        bake_stats_all.update(studio_bakes.compute_part_bake_stats(bakes))

    parts_out: dict[str, dict[str, Any]] = {}
    for ob in mesh_objs:
        pname = ob.name
        cm = concept_meas.get(pname) or {}
        bs = bake_stats_all.get(pname) or {}
        parts_out[pname] = {
            "part": pname,
            "sizeM": bs.get("sizeM"),
            "longestM": bs.get("longestM"),
            "localSpanM": bs.get("localSpanM"),
            "principalAxes": bs.get("principalAxes"),
            "ao": bs.get("ao"),
            "curvature": bs.get("curvature"),
            "thickness": bs.get("thickness"),
            "touchingParts": touching.get(pname, []),
            "measuredHex": cm.get("measuredHex"),
            "dominantPalette": cm.get("dominantPalette") or [],
            "shape": cm.get("shape"),
            "structure": cm.get("structure"),
            "conceptCropPath": cm.get("conceptCropPath"),
            "conceptCropMaskPath": cm.get("conceptCropMaskPath"),
            "sourceView": cm.get("sourceView"),
        }
    return {
        "ready": {k: v for k, v in ready.items() if k != "textureSets"},
        "parts": parts_out,
    }


def apply_material_process(
    objects,
    *,
    budget: dict[str, Any] | None = None,
    materials: dict[str, Any] | None = None,
    sheet=None,
    crops_dir: str | Path | None = None,
    auto_unwrap: bool = True,
    crease_deg: float = 43.0,
    high_poly_objects=None,
    ao_samples: int = 8,
    thickness_samples: int = 4,
    bevel_samples: int = 4,
) -> dict[str, Any]:
    """Run Stages 1 -> 2 -> 3 (explicit authored validation) -> 4 end-to-end on Blender mesh objects.

    Requires an explicit authored layer stack in `materials` for EVERY part. Stops immediately
    with `MissingAuthoredMaterialsError` if any part is unauthored (zero grey fallback, zero auto-assign).
    """
    import studio_bakes

    mesh_objs = [o for o in objects if o is not None and o.type == "MESH" and len(o.data.polygons) > 0]
    ready = studio_bakes.ready_check(
        mesh_objs, budget=budget, auto_unwrap=auto_unwrap, crease_deg=crease_deg, strict=True
    )

    required_keys = _required_part_keys_from_blender(mesh_objs)
    plan = validate_authored_plan(materials, required_parts=required_keys)
    part_tags, near_part_targets = collect_plan_proximity_requirements(plan)

    n_sets = int(ready["textureSetCount"])
    if n_sets > 1:
        for tset in ready["textureSets"]:
            si = int(tset["index"])
            seen_set_mats: dict[str, Any] = {}
            for ob in tset["allObjects"]:
                for mi in range(len(ob.data.materials)):
                    orig = ob.data.materials[mi]
                    if orig is None:
                        continue
                    key = f"{orig.name}_Set{si}"
                    if key not in seen_set_mats:
                        cp = orig.copy()
                        cp.name = key
                        seen_set_mats[key] = cp
                    ob.data.materials[mi] = seen_set_mats[key]
    for ob in mesh_objs:
        if len(ob.data.materials) == 0:
            m = bpy.data.materials.new(f"Mat_{ob.name}")
            m.use_nodes = True
            ob.data.materials.append(m)

    longest = float(ready["longestM"])
    touching = studio_bakes.compute_touching_parts(mesh_objs)
    concept_meas = extract_concept_part_measurements(mesh_objs, sheet, crops_dir=crops_dir) if sheet is not None else {}

    set_reports: list[dict[str, Any]] = []
    part_measurements: dict[str, dict[str, Any]] = {}
    for tset in ready["textureSets"]:
        si = int(tset["index"])
        atlas_size = int(tset["atlasSize"])
        set_objs = tset["allObjects"]
        shared_copies = tset["sharedCopyObjects"]
        sfx = f"_Set{si}" if n_sets > 1 else ""

        bakes = studio_bakes.bake_geometry_maps(
            set_objs,
            size=atlas_size,
            longest=longest,
            shared_copy_objects=shared_copies,
            high_poly_objects=high_poly_objects,
            part_material_tags=part_tags,
            near_part_targets=near_part_targets,
            all_scene_objects=mesh_objs,
            ao_samples=ao_samples,
            thickness_samples=thickness_samples,
            bevel_samples=bevel_samples,
        )

        bstats = studio_bakes.compute_part_bake_stats(bakes)
        for pn, bs in bstats.items():
            cm = concept_meas.get(pn) or {}
            part_measurements[pn] = {
                **bs,
                "touchingParts": touching.get(pn, []),
                "measuredHex": cm.get("measuredHex"),
                "dominantPalette": cm.get("dominantPalette") or [],
                "structure": cm.get("structure"),
                "conceptCropPath": cm.get("conceptCropPath"),
                "conceptCropMaskPath": cm.get("conceptCropMaskPath"),
                "sourceView": cm.get("sourceView"),
            }

        slot_key_map = {}
        for s_idx, mat in enumerate(bakes.get("materials") or []):
            base_mname = re.sub(r"_Set\d+$", "", mat.name)
            slot_key_map[s_idx] = base_mname

        maps = generate_maps(bakes, plan, part_key_by_slot=slot_key_map)

        for s_idx, mat in enumerate(bakes.get("materials") or []):
            base_mname = slot_key_map[s_idx]
            if base_mname in maps["slots"] and mat.name not in maps["slots"]:
                maps["slots"][mat.name] = maps["slots"][base_mname]

        wired = wire_generated_maps_in_blender(set_objs, maps, name_suffix=sfx)
        set_reports.append({
            "index": si,
            "atlasSize": atlas_size,
            "texelsPerMetre": tset["texelsPerMetre"],
            "parts": tset["partNames"],
            "bakeValidation": bakes["validation"],
            "wired": wired,
            "partMeta": maps["parts"],
        })

    ready_clean = {k: v for k, v in ready.items() if k != "textureSets"}
    plan_clean = {
        pname: {
            "layerTypes": [lyr["type"] for lyr in e["layers"]],
            "layerCount": len(e["layers"]),
            "layers": e["layers"],
            "tags": e["tags"],
            **({"intended_difference": e["intended_difference"]} if e.get("intended_difference") else {}),
        }
        for pname, e in plan.items()
    }
    return {
        "ready": ready_clean,
        "materialPlan": plan_clean,
        "partMeasurements": part_measurements,
        "textureSets": set_reports,
    }
