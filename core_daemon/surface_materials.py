"""Conservative, image-guided surface finishes for offline glTF reconstruction.

The supplied metallic and roughness values are material priors. A single RGB
observation cannot measure reflectance, height, or the incident lighting.
"""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def _png(rgb):
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG", compress_level=5)
    return stream.getvalue()


def _view(rgb, mask, limit):
    """Bound the working set and keep the studio matte out of mip levels."""
    rgb = np.asarray(rgb)
    mask = np.ones(rgb.shape[:2], bool) if mask is None else np.asarray(mask, bool)
    if rgb.dtype != np.uint8 or rgb.shape != (*mask.shape, 3) or mask.ndim != 2 or not mask.any():
        raise ValueError("Expected a uint8 RGB image and a nonempty matching foreground")
    if max(mask.shape) > limit:
        size = tuple(max(1, round(n * limit / max(mask.shape))) for n in mask.shape[::-1])
        # Pillow resizes RGBA in premultiplied alpha, avoiding a coloured fringe.
        source = Image.fromarray(np.dstack((rgb, mask.astype(np.uint8) * 255)))
        small = np.asarray(source.resize(size, Image.Resampling.BOX))
        rgb, mask = small[:, :, :3], small[:, :, 3] > 0
        if not mask.any():
            raise ValueError("No resolvable foreground at texture resolution")
    if not mask.all():
        nearest = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        rgb = rgb[tuple(nearest)]
    return rgb, mask


def _luma(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def _coating(rgb):
    """Evidence of pigment. Relative saturation survives smooth darkening."""
    peak = rgb.max(axis=2).astype(np.float32)
    chroma = peak - rgb.min(axis=2)
    ratio = chroma / np.maximum(peak, 32)
    return np.clip((ratio - 0.13) / 0.28, 0, 1) * np.clip((chroma - 8) / 16, 0, 1)


def _soft_light(rgb, mask):
    """Estimate only supported extrema inside a continuous material region.

    A diffuse ramp and an isolated edge are ambiguous. Require a change
    back towards the same baseline on *both* sides without crossing a
    silhouette, lettering or an abrupt change in surface colour.
    """
    y = _luma(rgb)
    tone = cv2.bilateralFilter(y, 5, 18, 1.0)
    tint = rgb.astype(np.float32) - y[:, :, None]
    peak = np.zeros_like(y)
    dip = np.zeros_like(y)
    for axis in (0, 1):
        hard = np.abs(np.diff(y, axis=axis)) > 32
        hard |= np.abs(np.diff(tint, axis=axis)).max(axis=2) > 14
        hard |= np.diff(mask, axis=axis)
        # Accumulate extrema over each unbroken run. Doubling the search
        # window at every step keeps shorter valid ranges at image edges.
        runs = np.pad(
            hard.cumsum(axis=axis, dtype=np.int32), [(1, 0) if k == axis else (0, 0) for k in (0, 1)]
        )
        region = runs.swapaxes(0, axis)
        low_l, low_r, high_l, high_r = [tone.swapaxes(0, axis).copy() for _ in range(4)]
        radius = 1
        while radius <= min(len(region) // 4, 32):
            clear = region[:-radius] == region[radius:]
            np.minimum(low_l[:-radius], low_l[radius:], out=low_l[radius:], where=clear)
            np.minimum(low_r[radius:], low_r[:-radius], out=low_r[:-radius], where=clear)
            np.maximum(high_l[:-radius], high_l[radius:], out=high_l[radius:], where=clear)
            np.maximum(high_r[radius:], high_r[:-radius], out=high_r[:-radius], where=clear)
            radius *= 2
        peak = np.maximum(peak, tone - np.maximum(low_l, low_r).swapaxes(0, axis))
        dip = np.maximum(dip, np.minimum(high_l, high_r).swapaxes(0, axis) - tone)

    # A neutral specular contribution washes out pigment. Remove equal
    # amounts of light per channel. Lift a shade by scaling its own hue.
    light = np.clip(np.minimum((peak - 14) * 0.48, (tone - 145) * 0.47), 0, 42)
    shade = np.clip(np.minimum((dip - 14) * 0.33, (105 - tone) * 0.32), 0, 20)
    change = (shade - light) * mask
    return np.clip(ndi.gaussian_filter(change, 1.25), -1.5 * light, 1.5 * shade)


def _clip_spots(delta, y, clipped, mask):
    """Compact, isolated clipped spots on textured surroundings only."""
    labels, _ = ndi.label(clipped)
    sizes = np.bincount(labels.ravel())
    small = clipped & (sizes[labels] <= 24) & ndi.binary_opening(clipped, np.ones((3, 3)))
    if not small.any():
        return delta
    clear = mask & ~clipped
    weight = np.maximum(ndi.uniform_filter(clear.astype(np.float32), 9), 0.01)
    local = ndi.uniform_filter(y * clear, 9) / weight
    variation = ndi.uniform_filter(y * y * clear, 9) / weight - local * local
    count = ndi.uniform_filter(clipped.astype(np.float32), 13) * 169
    glint = small & (weight > 0.5) & (local < 198) & (variation > 16) & (count < sizes[labels] + 0.5)
    return np.where(glint, np.minimum(delta, -24), delta)


def _broad_glare(rgb, mask):
    """Find blown-out diffuse shoulders crossing small holes and engraved detail.

    A hard white label has no smooth transition through both intermediate
    tones. Require those tones in the same low-gradient neutral region as
    a substantial clipped core. Keep the attenuation spatially local.
    """
    saturated = (rgb.min(axis=2) >= 251) & mask
    minimum = max(96, round(mask.sum() * 0.0011))
    if saturated.sum() < minimum:
        return None
    y = _luma(rgb)
    step = cv2.dilate(y, None) - cv2.erode(y, None)
    smooth = mask & (step < 34) & (y > 165) & (np.ptp(rgb, axis=2) < 30)
    labels, n = ndi.label(smooth)

    def support(region):
        return np.bincount(labels[region], minlength=n + 1)

    cores = support(saturated)
    required = np.maximum(48, cores * 0.06)
    valid = (
        (cores >= minimum) & (support(y < 208) >= required) & (support((y >= 208) & (y < 242)) >= required)
    )
    valid[0] = False
    if not valid.any():
        return None
    # Apply the same low-frequency light field over tiny dark details to
    # retain local contrast. The support fades before crossing other paint.
    region = valid[labels]
    reach = max(2, min(mask.shape) / 60)
    nearby = cv2.GaussianBlur(region.astype(np.float32), (0, 0), reach)
    core = cv2.GaussianBlur((region & saturated).astype(np.float32), (0, 0), reach * 4)
    strength = np.clip(nearby * 3, 0, 1) * np.clip(core * 9, 0, 1)
    tone = cv2.GaussianBlur(y, (0, 0), 1.3)
    return -0.68 * np.clip(tone - 153, 0, 100) * strength * mask * (1 - _coating(rgb))


def _separate_light(rgb, mask):
    """Apply bounded low-frequency adjustments at the original texture size."""
    if min(mask.shape) < 12 or mask.sum() < 96:
        return rgb
    sample, support = _view(rgb, mask, 768) if max(mask.shape) > 768 else (rgb, mask)
    if np.count_nonzero(np.bincount(np.rint(_luma(sample)[support]).astype(np.uint8))) < 5:
        return rgb
    delta = _soft_light(sample, support)
    glare = _broad_glare(sample, support)
    if glare is not None:
        delta = np.minimum(delta, glare)
    if delta.shape != mask.shape:
        delta = np.asarray(Image.fromarray(delta).resize(mask.shape[::-1], Image.Resampling.BILINEAR))
    y = _luma(rgb)
    white = rgb.min(axis=2).astype(np.float32)
    clipped = (white >= 246) & mask
    if clipped.any():
        delta = _clip_spots(delta, y, clipped, mask)
    lift = np.clip(delta / np.maximum(y, 1), 0, 0.34)
    remove = np.minimum(np.maximum(-delta, 0), white * 0.3)
    out = rgb * (1 + lift[:, :, None])
    out -= remove[:, :, None]
    out = np.rint(np.clip(out, 0, 255, out=out), out=out).astype(np.uint8)
    # Opposite boundaries of a cylindrical chart can carry the same sample.
    if np.array_equal(rgb[0], rgb[-1]):
        out[[0, -1]] = np.rint(out[[0, -1]].mean(axis=0))
    if not mask.all():
        nearest = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        out = out[tuple(nearest)]
    return out


def _finish(rgb, mask, metallic, roughness, swatch_level=None):
    """Encode linear G roughness and B metallic. Leave R unused (white)."""
    periodic = swatch_level is not None or np.array_equal(rgb[0], rgb[-1])
    if max(mask.shape) > 512:
        rgb, mask = _view(rgb, mask, 512)
    if min(mask.shape) < 8 or mask.sum() < 96:
        return None
    y = _luma(rgb)
    # Avoid manufacturing a roughness halo along flat region boundaries.
    if np.count_nonzero(np.bincount(np.rint(y[mask]).astype(np.uint8))) < 5:
        return None
    # Local, band-limited texture contrast survives smooth lighting changes.
    # Reject saturated highlights and strong colour edges (e.g. a logo).
    chroma = np.ptp(rgb, axis=2).astype(np.float32)
    paint = ndi.gaussian_filter(chroma, 1.5)
    # A donor swatch is already band-limited around its target tint. A
    # second high-pass would erase the quieter parts of a sampled finish.
    if swatch_level is None:
        detail = ndi.gaussian_filter(y, 2.1) - ndi.gaussian_filter(y, 0.65)
    else:
        detail = y - swatch_level
    reliable = np.clip(1 - np.abs(chroma - paint) / 16, 0, 1)
    reliable *= np.clip((225 - y) / 35, 0, 1) * np.clip((y - 12) / 20, 0, 1)
    if swatch_level is None:
        step = ndi.maximum_filter(y, 3) - ndi.minimum_filter(y, 3)
        reliable *= np.clip((56 - ndi.maximum_filter(step, 9)) / 26, 0, 1)
        # On a flat printed stroke a single transition accounts for the
        # entire range. Fine texture supplies several intermediate tones.
        jump = np.maximum(*(np.abs(np.diff(y, axis=i, prepend=y.take([0], axis=i))) for i in (0, 1)))
        spread = ndi.maximum_filter(y, 11) - ndi.minimum_filter(y, 11)
        reliable *= np.clip((0.9 - ndi.maximum_filter(jump, 11) / np.maximum(spread, 1)) / 0.3, 0, 1)
    grain = ndi.gaussian_filter(np.maximum(np.abs(detail) - 1.25, 0) * reliable, 0.9)
    grain = np.clip(grain / 9, 0, 1)
    # A bright patch on a dielectric carries no evidence of bare metal.
    coating = _coating(rgb) if metallic else 0
    green = np.clip(roughness + 0.11 * grain, 0, 1)
    blue = metallic * (1 - 0.80 * coating) * (1 - 0.14 * grain)
    packed = np.empty_like(rgb)
    packed[:, :, 0] = 255
    packed[:, :, 1] = np.rint(green * 255)
    packed[:, :, 2] = np.rint(blue * 255)
    if periodic:
        packed[[0, -1]] = np.rint(packed[[0, -1]].mean(axis=0))
    # A solid map offers no more surface information than scalar factors.
    values = packed[mask, 1:]
    lo, hi = np.percentile(values, [1, 99], axis=0)
    if np.max(hi - lo) < 4:
        return None
    return _png(packed)


def _integral(field):
    return np.pad(field.cumsum(axis=0, dtype=np.float64).cumsum(axis=1), ((1, 0), (1, 0)))


def _donor_patch(donor, target):
    """Borrow only fine luminance variation from a contiguous matching swatch."""
    rgb, mask = _view(*donor, 768)
    y = _luma(rgb)
    level = float(_luma(target))
    chroma = rgb.astype(np.float32) - y[:, :, None]
    tint = target - level
    if np.ptp(target) < 30:
        same = np.ptp(rgb, axis=2) < 30
    else:
        match = chroma @ tint
        same = (np.ptp(rgb, axis=2) > 22) & (
            match > 0.96 * np.linalg.norm(chroma, axis=2) * np.linalg.norm(tint)
        )
    # Exclude outlines, blown highlights, deep shadows and sharp markings.
    same &= mask & (np.abs(y - level) < 44) & (y > 18) & (y < 213)
    residual = ndi.gaussian_filter(y, 0.55) - ndi.gaussian_filter(y, 2.2)
    same &= np.abs(residual) < 17
    same = ndi.binary_erosion(same)
    if same.sum() < 96:
        return None
    support = _integral(same)
    energy = _integral(residual**2)
    distance = _integral(np.abs(y - level))
    # Prefer larger contiguous samples over isolated, high-contrast detail.
    for h, w in ((32, 96), (24, 64), (16, 40), (12, 24), (8, 16), (8, 12)):
        if h > len(mask) or w > mask.shape[1]:
            continue

        def total(table):
            return table[h:, w:] - table[:-h, w:] - table[h:, :-w] + table[:-h, :-w]

        rows, cols = np.where(total(support) == h * w)
        if not len(rows):
            continue
        rms = np.sqrt(np.maximum(0, total(energy)[rows, cols] / (h * w)))
        good = (rms > 1.25) & (rms < 7)
        if not good.any():
            continue
        cost = total(distance)[rows, cols] / (h * w) + 3 * np.abs(rms - 4)
        k = np.argmin(np.where(good, cost, np.inf))
        i, j = rows[k], cols[k]
        # Recompute *inside* the swatch. A bright logo just outside its
        # boundary must not leave an edge in an otherwise uniform finish.
        sample = y[i : i + h, j : j + w]
        patch = ndi.gaussian_filter(sample, 0.55) - ndi.gaussian_filter(sample, 2.2)
        # Preserve the chosen tint. Feather the two V edges to the same value
        # for cylindrical seams, without copying markings around a cylinder.
        texture = np.clip(patch - patch.mean(), -12, 12)
        texture[[1, -2]] *= 0.5
        texture[[0, -1]] = 0
        swatch = target * (1 + texture[:, :, None] / max(level, 45))
        swatch = np.rint(np.clip(swatch, 0, 255)).astype(np.uint8)
        if _luma(swatch).std() >= 1:
            return swatch
    return None


def surface_material(
    writer,
    name,
    *,
    image=None,
    mask=None,
    color=None,
    donor=None,
    metallic=None,
    roughness=None,
    inferred=False,
    delit=False,
):
    """Add a projected image, inferred finish, or scalar fallback to a GLB.

    Images and donor=(rgb, foreground) are uint8 sRGB. The donor patch spans
    local UV [0,1] with its long axis along U. Direct projection keeps the
    original view coordinates, including the masked margins. Set delit on
    charts built from views whose lighting was already separated upstream.
    """
    if metallic is None or roughness is None:
        raise ValueError("Both metallic and roughness material parameters are required")
    if not (0 <= metallic <= 1 and 0 <= roughness <= 1):
        raise ValueError("Material factors must be in [0,1]")
    swatch_level = None
    if image is None:
        color = np.asarray(color, dtype=np.float32)
        if color.shape != (3,) or not np.isfinite(color).all():
            raise ValueError("A finite RGB color is required without an image")
        color = np.clip(color, 0, 255)
        image = _donor_patch(donor, color) if donor is not None else None
        if image is None:
            return writer.material(
                name, color=color, source="constant", metallic=metallic, roughness=roughness
            )
        mask, inferred = None, True
        swatch_level = _luma(color)
    rgb, mask = _view(image, mask, 2048)
    if inferred and np.all(rgb == rgb[0, 0]):
        return writer.material(
            name, color=rgb[0, 0], source="constant", metallic=metallic, roughness=roughness
        )
    if swatch_level is None and not delit:
        rgb = _separate_light(rgb, mask)
    packed = _finish(rgb, mask, metallic, roughness, swatch_level)
    return writer.material(
        name,
        texture=_png(rgb),
        packed=packed,
        source="inferred" if inferred else "projected",
        metallic=metallic,
        roughness=roughness,
    )
