"""The small picture of a model that the app draws and the daemon keeps."""
import base64

from fastapi.testclient import TestClient

from core_daemon.api import create_app
from core_daemon.store import Store

PIXEL = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def test_a_thumbnail_comes_back_as_it_was_sent(tmp_path):
    with TestClient(create_app(Store(tmp_path), "t" * 32), headers={"Authorization": "Bearer " + "t" * 32}) as web:
        sent = {"dataUrl": "data:image/png;base64," + base64.b64encode(PIXEL).decode()}
        assert web.post("/assets/glb-demo123/thumbnail", json=sent).status_code == 200
        assert web.get("/assets/glb-demo123/thumbnail").content == PIXEL
