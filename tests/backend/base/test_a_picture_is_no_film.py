"""What counts as a video among the files people give."""
import cv2
import numpy as np
import pytest
from PIL import Image

from core_daemon import references


@pytest.fixture
def numbered(monkeypatch):
    """OpenCV as it reads pictures where it has no decoder of its own for them: numbered ones as one film."""
    opened = cv2.VideoCapture
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: opened(path, cv2.CAP_IMAGES))


def test_pictures_numbered_in_a_row_are_pictures(tmp_path, numbered):
    for i in range(4):
        Image.new("RGB", (64, 48), (i * 40, 0, 0)).save(tmp_path / f"view_{i}.png")
    assert cv2.VideoCapture(str(tmp_path / "view_0.png")).get(cv2.CAP_PROP_FRAME_COUNT) == 4, "or this test shows nothing"
    assert not references.is_video(tmp_path / "view_0.png") and references.video_frames(tmp_path / "view_0.png") is None


def test_a_film_is_a_film(tmp_path):
    path = tmp_path / "clip_1.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(6):
        out.write(cv2.cvtColor(np.full((48, 64, 3), i * 30, "uint8"), cv2.COLOR_RGB2BGR))
    out.release()
    assert references.is_video(path)
