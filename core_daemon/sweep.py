"""Section geometry shared by the solid modeller and the effect compiler."""

import numpy as np


def profiles(profile, width, height, roll) -> np.ndarray:
    """For each of N stations, scale the M points in local X/Y, then turn by degrees about the path.
    The result is N × M × 2. The caller chooses the stations, frame and topology of the surface."""
    shape = np.asarray(profile, float)
    scales = np.stack([width, height], axis=1)
    angle = np.radians(roll)
    if shape.ndim != 2 or shape.shape[1] != 2 or scales.ndim != 2 or angle.shape != (len(scales),):
        raise ValueError("A 2D profile and equal-length width, height and roll vectors are required")
    x, y = (shape[:, axis] * scales[:, axis, None] for axis in range(2))
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return np.stack((x * c - y * s, x * s + y * c), axis=-1)
