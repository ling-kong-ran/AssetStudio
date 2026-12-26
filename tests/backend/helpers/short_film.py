"""A small video, for tests of what is done with the videos a person sends."""

from __future__ import annotations

import cv2
import numpy as np


def write(path, frames: int = 20, rate: int = 10):
    """`frames` pictures of 64 x 48 in which a white bar moves to the right."""
    path.parent.mkdir(parents=True, exist_ok=True)
    film = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), rate, (64, 48))
    for number in range(frames):
        picture = np.zeros((48, 64, 3), np.uint8)
        picture[:, number * 60 // frames:number * 60 // frames + 6] = 255
        film.write(picture)
    film.release()
    return path
