"""Range transport from the daemon to an isolated rendering page."""
from types import SimpleNamespace

import pytest

from core_daemon import headless


def request(source, value):
    received = {}
    route = SimpleNamespace(request=SimpleNamespace(headers={"range": value} if value else {}), fulfill=received.update)
    headless.serve_bytes(route, source, "application/octet-stream")
    return received


@pytest.mark.parametrize("disk", [True, False])
def test_segments_do_not_repeat_the_whole_file_or_read_past_the_end(tmp_path, disk):
    content = b"\x00\x13\x81\x23\x09\x80\x85\xae\x7f\xfa"
    source = content
    if disk:
        source = tmp_path / "file"
        source.write_bytes(content)
    responses = [request(source, f"bytes={n}-{n + 3}") for n in (0, 4, 8)]
    assert all(r["status"] == 206 and r["content_type"] == "application/octet-stream" for r in responses)
    assert [r["headers"]["Content-Range"] for r in responses] == ["bytes 0-3/10", "bytes 4-7/10", "bytes 8-9/10"]
    assert b"".join(r["body"] for r in responses) == content
    assert (request(source, None)["path"] == source if disk else request(source, None)["body"] == content)
    for wrong in ("bytes=10-12", "bytes=4-1", "bytes=-4", "bytes=2-4,8-9", "items=0-1"):
        response = request(source, wrong)
        assert response["status"] == 416 and response["headers"] == {"Content-Range": "bytes */10"}


def test_missing_or_replaced_file_is_not_a_successful_range(tmp_path):
    source = tmp_path / "file"
    source.write_bytes(b"123456")
    assert request(source, "bytes=0-2")["body"] == b"123"
    source.write_bytes(b"12")
    assert request(source, "bytes=3-5")["status"] == 416
    source.unlink()
    assert request(source, "bytes=3-5")["status"] == 500
