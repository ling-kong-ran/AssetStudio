"""Colours of light: linear sRGB from what a person writes, from a temperature and from a spectrum."""

from __future__ import annotations

import numpy as np

LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
XYZ_TO_RGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])


def linear(srgb: np.ndarray) -> np.ndarray:
    srgb = np.asarray(srgb, float)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def encoded(light: np.ndarray) -> np.ndarray:
    light = np.clip(light, 0, 1)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)


def written(color: str) -> np.ndarray:
    """#RRGGBB as linear light."""
    return linear(np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255)


def _lobe(x, middle, below, above):
    return np.exp(-0.5 * ((x - middle) * np.where(x < middle, below, above)) ** 2)


def observer(nm: np.ndarray) -> np.ndarray:
    """How the eye of the CIE 1931 observer sees each wavelength, [n, xyz]. Fit of Wyman, Sloan and Shirley, 2013."""
    nm = np.asarray(nm, float)
    x = 1.056 * _lobe(nm, 599.8, 0.0264, 0.0323) + 0.362 * _lobe(nm, 442.0, 0.0624, 0.0374) - 0.065 * _lobe(nm, 501.1, 0.0490, 0.0382)
    y = 0.821 * _lobe(nm, 568.8, 0.0213, 0.0247) + 0.286 * _lobe(nm, 530.9, 0.0613, 0.0322)
    z = 1.217 * _lobe(nm, 437.0, 0.0845, 0.0278) + 0.681 * _lobe(nm, 459.0, 0.0385, 0.0725)
    return np.stack([x, y, z], -1)


def temperature(kelvin: float) -> np.ndarray:
    """Colour of a glowing body with luminance 1."""
    nm = np.arange(380.0, 781.0, 5.0)
    glow = 1 / (nm**5 * (np.exp(1.4387769e7 / (nm * kelvin)) - 1))
    return of_luminance_one(np.maximum(XYZ_TO_RGB @ (glow @ observer(nm)), 0))


def of_luminance_one(rgb: np.ndarray) -> np.ndarray:
    return rgb / (rgb @ LUMINANCE)
