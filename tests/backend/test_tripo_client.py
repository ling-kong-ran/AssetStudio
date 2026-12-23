"""Tripo v3 client against a local fake of the API (no network, no credits)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from core_daemon.tripo_client import DEFAULT_BASE_URL, DEFAULT_MODEL, TripoClient, TripoError, _normalize_base_url, _normalize_model

GLB = b"glTF" + b"\x00" * 60


class _FakeTripo(BaseHTTPRequestHandler):
    state: dict = {}

    def log_message(self, *_a):  # keep pytest output clean
        pass

    def _send(self, status: int, payload: dict, headers: dict | None = None):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        st = self.state
        if self.path.startswith("/blob/"):
            st["download_auth"] = self.headers.get("Authorization")  # first: the client may be done once it has the body
            self.send_response(200)
            self.send_header("Content-Length", str(len(GLB)))
            self.end_headers()
            self.wfile.write(GLB)
            return
        if self.headers.get("Authorization") != "Bearer tsk_test":
            return self._send(401, {"code": 1002, "message": "Authentication failed"})
        if self.path.startswith("/v3/tasks/"):
            st["polls"] = st.get("polls", 0) + 1
            n = st["polls"]
            if n == 1:
                return self._send(200, {"code": 0, "data": {"task_id": "t1", "status": "queued", "progress": 0}})
            if n == 2:
                return self._send(200, {"code": 0, "data": {"task_id": "t1", "status": "running", "progress": 55}})
            host = self.headers.get("Host")
            return self._send(200, {"code": 0, "data": {
                "task_id": "t1", "status": "success", "progress": 100, "credits_consumed": 30, "files_expired": False,
                "output": {"model_url": f"http://{host}/blob/model_pbr.glb", "rendered_image_url": f"http://{host}/blob/r.webp"}}})
        if self.path == "/v3/account/balance":
            return self._send(200, {"code": 0, "data": {"balance": 1234.0, "frozen": 0.0}})
        self._send(404, {"code": 4001, "message": "not found"})

    def do_POST(self):
        st = self.state
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        if self.headers.get("Authorization") != "Bearer tsk_test":
            return self._send(401, {"code": 1002, "message": "Authentication failed"})
        if self.path == "/v3/files":
            st["uploads"] = st.get("uploads", 0) + 1
            if st.get("throttle_first_upload") and st["uploads"] == 1:
                return self._send(429, {"code": 1007, "message": "rate limited"}, {"Retry-After": "0"})
            st["upload_ok"] = b'Content-Disposition: form-data; name="file"; filename="' in body and b"\x89PNG" in body
            st["upload_name"] = body.split(b'filename="', 1)[1].split(b'"', 1)[0].decode() if b'filename="' in body else None
            return self._send(200, {"code": 0, "data": {"file_token": "file_abc"}})
        if self.path == "/v3/generation/image-to-model":
            st["create_body"] = json.loads(body)
            if st.get("broke"):
                return self._send(403, {"code": 2010, "status": "error", "message": "Insufficient balance"})
            return self._send(200, {"code": 0, "data": {"task_id": "t1"}})
        self._send(404, {"code": 4001, "message": "not found"})


@pytest.fixture()
def fake_tripo():
    _FakeTripo.state = {}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeTripo)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v3", _FakeTripo.state
    srv.shutdown()


def _png(tmp_path: Path) -> Path:
    from PIL import Image

    p = tmp_path / "iso.png"
    Image.new("RGB", (300, 260), (200, 120, 220)).save(p)
    return p


def test_image_to_glb_uploads_generates_and_downloads(tmp_path: Path, fake_tripo):
    base, st = fake_tripo
    seen = []
    c = TripoClient("tsk_test", base, "v3.0-20250812", sleep=lambda s: None)
    res = c.image_to_glb(_png(tmp_path), tmp_path / "out" / "tripo.glb", on_progress=lambda s, p: seen.append((s, p)))
    assert Path(res["glbPath"]).read_bytes() == GLB
    assert res["taskId"] == "t1" and res["creditsConsumed"] == 30 and res["model"] == "v3.0-20250812"
    assert st["upload_ok"]
    assert st["create_body"] == {"input": "file_abc", "model": "v3.0-20250812", "texture": True, "pbr": True, "texture_quality": "standard"}
    assert [s for s, _ in seen] == ["queued", "queued", "running", "success"]
    assert st["download_auth"] is None, "the signed download URL must not receive the API key"
    assert c.balance()["balance"] == 1234.0


def test_errors_map_to_actionable_messages(tmp_path: Path, fake_tripo):
    base, st = fake_tripo
    st["broke"] = True
    c = TripoClient("tsk_test", base, sleep=lambda s: None)
    with pytest.raises(TripoError) as ei:
        c.image_to_glb(_png(tmp_path), tmp_path / "x.glb")
    assert ei.value.code == 2010 and "额度不足" in str(ei.value)
    assert not (tmp_path / "x.glb").exists()
    with pytest.raises(TripoError) as ei2:
        TripoClient("tsk_wrong", base, sleep=lambda s: None).balance()
    assert ei2.value.code == 1002 and "Key" in str(ei2.value)


def test_rate_limited_requests_are_retried(tmp_path: Path, fake_tripo):
    base, st = fake_tripo
    st["throttle_first_upload"] = True
    waits = []
    c = TripoClient("tsk_test", base, sleep=waits.append)
    assert c.upload_image(_png(tmp_path)) == "file_abc"
    assert st["uploads"] == 2 and waits == [0.0]


def test_stale_v2_defaults_are_upgraded():
    assert _normalize_base_url("https://api.tripo3d.ai/v2/openapi") == DEFAULT_BASE_URL
    assert _normalize_base_url("") == DEFAULT_BASE_URL
    assert _normalize_base_url("http://127.0.0.1:9/v3/") == "http://127.0.0.1:9/v3"
    assert _normalize_model("v2.5-20250123") == DEFAULT_MODEL
    assert _normalize_model("v3.0-20250812") == "v3.0-20250812"
