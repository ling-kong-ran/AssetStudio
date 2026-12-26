"""The small picture of a model that the app draws and the daemon keeps."""
import base64

import pytest
from fastapi.testclient import TestClient

from core_daemon.api import create_app
from core_daemon.store import Store

PIXEL = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


@pytest.mark.parametrize("picture", [PIXEL, PIXEL + bytes(3 << 20)], ids=["small", "large"])
def test_a_thumbnail_comes_back_as_it_was_sent(tmp_path, picture):
    with TestClient(create_app(Store(tmp_path), "t" * 32), headers={"Authorization": "Bearer " + "t" * 32}) as web:
        sent = {"dataUrl": "data:image/png;base64," + base64.b64encode(picture).decode()}
        assert web.post("/assets/glb-demo123/thumbnail", json=sent).status_code == 200
        assert web.get("/assets/glb-demo123/thumbnail").content == picture
        assert web.post("/assets/glb-demo123/thumbnail", json={"dataUrl": "data:image/png;base64,AA=="}).status_code == 422
