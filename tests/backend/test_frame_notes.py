"""Frame notes shared by the local service, MCP, and the editor command queue."""
import asyncio
import base64
from io import BytesIO
import json
from pathlib import Path
import re
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from core_daemon import frame_notes
from core_daemon.api import create_app
from core_daemon.mcp_server import create_mcp
from core_daemon.store import Problem, Store


TOKEN = "frame-note-local-service-test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
NOTE_KEYS = {
    "id", "frame", "itemId", "itemName", "layerId", "layerName", "comment", "status",
    "beforeRevision", "afterRevision", "progress", "steps", "reply", "createdAt", "updatedAt",
}


async def mcp_call(server, name, **arguments):
    content = await server.call_tool(name, arguments)
    return json.loads(content[0].text)


def make_capture_png(dimensions, mode="RGB"):
    buffer = BytesIO()
    Image.new(mode, dimensions, "sienna").save(buffer, format="PNG", compress_level=0)
    png = buffer.getvalue()
    return png, "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def test_frame_note_lifecycle_survives_reopen(tmp_path):
    store = Store(tmp_path)
    note = frame_notes.create_note(store, frame=179, comment="粒子消失得太早", item_id="mist",
                                   item_name="雾", layer_id="form1", layer_name="粒子",
                                   before_revision="revision-initial")
    ident = note["id"]
    assert re.fullmatch(r"note_[0-9a-f]{12}", ident)
    assert set(note) == NOTE_KEYS
    assert note == {
        "id": ident, "frame": 179, "comment": "粒子消失得太早", "itemId": "mist", "itemName": "雾",
        "layerId": "form1", "layerName": "粒子", "status": "open", "progress": None,
        "steps": [], "reply": None, "beforeRevision": "revision-initial", "afterRevision": None,
        "createdAt": note["createdAt"], "updatedAt": note["updatedAt"],
    }
    assert 0 < note["createdAt"] <= note["updatedAt"]
    reopened = Store(tmp_path)
    assert frame_notes.get_note(reopened, ident) == note
    assert frame_notes.list_notes(reopened, status="open") == [note]

    working = frame_notes.update_note(reopened, ident, status="in_progress", progress="Extending",
                                      step_message="Read emitter settings")
    done = frame_notes.update_note(store, ident, status="resolved", progress="Rendered",
                                   step_message="Rendered frame 179", reply="Particle lifetime extended",
                                   after_revision="revision-edited")
    assert working["status"] == "in_progress" and working["progress"] == "Extending"
    assert done["steps"][:1] == working["steps"]
    assert [step["message"] for step in done["steps"]] == ["Read emitter settings", "Rendered frame 179"]
    assert all(set(step) == {"ts", "message"} and isinstance(step["ts"], float) for step in done["steps"])
    assert done["beforeRevision"] == "revision-initial" and done["afterRevision"] == "revision-edited"
    assert done["reply"] == "Particle lifetime extended" and done["progress"] == "Rendered"
    assert done["createdAt"] == note["createdAt"] <= working["updatedAt"] <= done["updatedAt"]
    assert frame_notes.list_notes(reopened, status="open") == []
    assert frame_notes.list_notes(reopened, status="resolved") == [done]
    assert frame_notes.delete_note(reopened, ident) == {"ok": True, "id": ident}
    assert frame_notes.list_notes(Store(tmp_path)) == []
    with pytest.raises(Problem, match="找不到指定的帧批注") as missing:
        frame_notes.get_note(store, ident)
    assert missing.value.status == 404


def test_list_orders_by_frame_then_creation_time(tmp_path):
    store = Store(tmp_path)
    with patch.object(frame_notes, "time") as clock:
        clock.time.side_effect = [1.0, 2.0, 3.0, 4.0, 5.0]
        last = frame_notes.create_note(store, frame=179, comment="End")
        first_on_frame = frame_notes.create_note(store, frame=10, comment="First annotation")
        first = frame_notes.create_note(store, frame=0, comment="Start")
        second_on_frame = frame_notes.create_note(store, frame=10, comment="Second annotation")
        updated = frame_notes.update_note(store, first_on_frame["id"], progress="Read")
    expected = [first, updated, second_on_frame, last]
    assert frame_notes.list_notes(store) == expected
    assert frame_notes.list_notes(store, status="open") == expected


@pytest.mark.parametrize("invalid", [
    {"frame": -1}, {"frame": 180}, {"frame": 3.5}, {"frame": True},
    {"layer_id": "lighting"}, {"comment": None}, {"comment": 8}, {"comment": ""}, {"comment": "   "},
    pytest.param({"comment": "光" * 1001}, id="overlong-comment"),
])
def test_store_rejects_invalid_note_without_inserting(tmp_path, invalid):
    store = Store(tmp_path)
    with pytest.raises(Problem) as error:
        frame_notes.create_note(store, **{"frame": 32, "comment": "Review", **invalid})
    assert error.value.status == 422
    assert frame_notes.list_notes(store) == []


def test_store_rejects_invalid_status_without_changing_note(tmp_path):
    store = Store(tmp_path)
    note = frame_notes.create_note(store, frame=3, comment="Review")
    with pytest.raises(Problem) as update_error:
        frame_notes.update_note(store, note["id"], status="working", step_message="Editing")
    assert update_error.value.status == 422
    with pytest.raises(Problem) as filter_error:
        frame_notes.list_notes(store, status="working")
    assert filter_error.value.status == 422
    assert frame_notes.get_note(store, note["id"]) == note


def test_http_note_lifecycle_auth_and_validation(tmp_path):
    app = create_app(Store(tmp_path), TOKEN)
    initial = {"frame": 0, "comment": "Adjust glow", "itemId": "rune", "itemName": "Rune",
               "layerId": "form0", "layerName": "Glow", "beforeRevision": "r0"}
    with TestClient(app) as client:
        assert client.post("/notes", json=initial).status_code == 401
        assert client.get("/notes").status_code == 401
        assert client.get("/notes/events").status_code == 401
        created = client.post("/notes", json=initial, headers=HEADERS)
        assert created.status_code == 200, created.text
        assert created.json()["ok"] is True
        note = created.json()["note"]
        assert set(note) == NOTE_KEYS and all(note[key] == value for key, value in initial.items())
        route = f"/notes/{note['id']}"
        progress = {"status": "in_progress", "stepMessage": "Editing glow", "progress": "Editing",
                    "reply": "Checking intensity", "beforeRevision": "r1", "afterRevision": "r2"}
        assert client.post(route + "/progress", json=progress).status_code == 401
        assert client.post(route + "/delete").status_code == 401
        client.headers.update(HEADERS)
        assert client.get("/notes?status=open").json() == {"notes": [note]}
        for invalid in ({"frame": -1}, {"frame": 180}, {"frame": 4.5}, {"layerId": "invalid"}):
            assert client.post("/notes", json={**initial, **invalid}).status_code == 422
        assert client.post(route + "/progress", json={"status": "unknown"}).status_code == 422
        assert client.get("/notes?status=open").json() == {"notes": [note]}
        updated = client.post(route + "/progress", json=progress)
        assert updated.status_code == 200, updated.text
        assert updated.json()["ok"] is True
        result = updated.json()["note"]
        assert all(result[key] == value for key, value in progress.items() if key != "stepMessage")
        assert [step["message"] for step in result["steps"]] == [progress["stepMessage"]]
        assert client.get("/notes?status=open").json() == {"notes": []}
        assert client.get("/notes").json() == {"notes": [result]}
        assert client.post(route + "/delete").json() == {"ok": True, "id": note["id"]}
        missing = client.post(route + "/progress", json=progress)
        assert missing.status_code == 404 and missing.json()["detail"] == "找不到指定的帧批注"


def test_step_history_bounds_and_empty_updates(tmp_path):
    store = Store(tmp_path)
    note = frame_notes.create_note(store, frame=0, comment="Track each pass")
    for number in range(42):
        frame_notes.update_note(store, note["id"], step_message=f"Pass {number}")
    steps = frame_notes.get_note(store, note["id"])["steps"]
    assert [step["message"] for step in steps] == [f"Pass {number}" for number in range(2, 42)]
    updated = frame_notes.update_note(store, note["id"], step_message="光" * 245)
    assert [step["message"] for step in updated["steps"]] == [step["message"] for step in steps[1:]] + ["光" * 240]
    blank = frame_notes.update_note(store, note["id"], step_message="   ", status="accepted")
    assert blank["status"] == "accepted" and blank["steps"] == updated["steps"]


def test_note_stream_delivers_committed_changes_and_disconnects(tmp_path):
    store = Store(tmp_path / "studio")
    app = create_app(store, TOKEN)

    async def read_events():
        # TestClient buffers streaming bodies until EOF. Drive an authenticated ASGI
        # connection to observe the same wire messages a connected editor receives.
        incoming, outgoing = asyncio.Queue(), asyncio.Queue()
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
                 "method": "GET", "scheme": "http", "path": "/notes/events", "query_string": b"",
                 "headers": [(b"authorization", HEADERS["Authorization"].encode())]}
        stream = asyncio.create_task(app(scope, incoming.get, outgoing.put))
        try:
            async with asyncio.timeout(5):
                start = await outgoing.get()
                assert start["type"] == "http.response.start" and start["status"] == 200
                assert dict(start["headers"])[b"content-type"].startswith(b"text/event-stream")
                assert (await outgoing.get())["body"] == b": keepalive\n\n"
                await asyncio.to_thread(frame_notes.create_note, Store(tmp_path / "other"), frame=0, comment="other")
                note = await asyncio.to_thread(frame_notes.create_note, store, frame=1, comment="观察火花")
                update = await asyncio.to_thread(frame_notes.update_note, store, note["id"], status="in_progress")
                await asyncio.to_thread(frame_notes.delete_note, store, note["id"])
                for kind, data in [("note.created", note), ("note.updated", update), ("note.deleted", {"id": note["id"]})]:
                    block = (await outgoing.get())["body"].decode("utf-8")
                    assert block.endswith("\n\n")
                    event, payload = block.rstrip("\n").splitlines()
                    assert event == "event: " + kind
                    assert payload.startswith("data: ") and json.loads(payload[6:]) == data
        finally:
            await incoming.put({"type": "http.disconnect"})
            await asyncio.wait_for(stream, timeout=2)

    asyncio.run(read_events())


def test_mcp_wait_and_list_follow_http_created_note(tmp_path):
    store = Store(tmp_path)
    server = create_mcp(Store(tmp_path))
    args = {"frame": 12, "comment": "Verify the first burst"}
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        async def wait_and_create():
            assert await mcp_call(server, "list_frame_notes") == {"notes": []}
            assert await mcp_call(server, "wait_for_frame_notes", timeout_seconds=0) == {
                "notes": [], "timedOut": True,
            }
            pending = asyncio.create_task(mcp_call(server, "wait_for_frame_notes", timeout_seconds=10))
            try:
                finished, _ = await asyncio.wait({pending}, timeout=0.05)
                assert not finished
                note = client.post("/notes", json=args).json()["note"]
                assert await asyncio.wait_for(pending, 4) == {"notes": [note], "timedOut": False}
                assert await mcp_call(server, "list_frame_notes", status="open") == {"notes": [note]}
                assert await mcp_call(server, "wait_for_frame_notes", timeout_seconds=0) == {
                    "notes": [note], "timedOut": False,
                }
            finally:
                if not pending.done():
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)

        asyncio.run(wait_and_create())


def test_mcp_seek_and_report_queue_workspace_commands(tmp_path):
    store = Store(tmp_path)
    server = create_mcp(store)
    note = frame_notes.create_note(store, frame=42, comment="Review flare", item_id="flare", layer_id="form0")
    seek = asyncio.run(mcp_call(server, "seek_timeline", frame=42, item_id="flare", layer_id="form0",
                                wait_seconds=0))
    assert seek["status"] == "queued"
    claimed = store.claim("ui")
    assert claimed["id"] == seek["id"]
    assert claimed["command"] == {"type": "timeline.seek", "frame": 42, "itemId": "flare", "layerId": "form0"}
    assert store.ack(claimed["id"], "ui", claimed["lease"], {"ok": True})["status"] == "succeeded"

    report = asyncio.run(mcp_call(server, "report_note_progress", note_id=note["id"], status="in_progress",
                                  step_message="Reading energy layer", before_revision="r1",
                                  current_step=1, total_steps=2, wait_seconds=0))
    assert report["ok"] is True and report["liveJob"]["status"] == "queued"
    stored = frame_notes.get_note(Store(tmp_path), note["id"])
    assert stored == report["note"]
    assert stored["status"] == "in_progress" and stored["beforeRevision"] == "r1"
    assert stored["progress"] == stored["steps"][0]["message"] == "Reading energy layer"
    live = store.claim("ui")
    assert live["id"] == report["liveJob"]["id"]
    assert live["command"] == {"type": "ai.live.status", "active": True, "noteId": note["id"],
                               "frame": 42, "itemId": "flare", "layerId": "form0",
                               "step": "Reading energy layer", "currentStep": 1, "totalSteps": 2}
    done = asyncio.run(mcp_call(server, "report_note_progress", note_id=note["id"], status="resolved",
                                step_message="Checked frame", after_revision="r2", reply="Looks good",
                                wait_seconds=0))
    assert done["note"]["beforeRevision"] == "r1" and done["note"]["afterRevision"] == "r2"
    assert done["note"]["reply"] == "Looks good" and len(done["note"]["steps"]) == 2
    assert store.claim("ui")["command"]["active"] is False


def test_mcp_capture_waits_for_ui_and_writes_actual_png(tmp_path):
    store = Store(tmp_path)
    server = create_mcp(store)
    dimensions = (960, 480)
    png, url = make_capture_png(dimensions)
    assert len(url) > 1024 * 1024
    capture = {"frame": 32, "width": dimensions[0], "height": dimensions[1], "imageDataUrl": url}
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as client:
        async def capture_and_ack():
            task = asyncio.create_task(mcp_call(server, "capture_viewport_frame", frame=32, item_id="smoke",
                                                layer_id="form1", max_width=960, wait_seconds=10))
            try:
                async with asyncio.timeout(5):
                    while not (job := client.get("/commands/next?clientId=ui").json()["job"]):
                        await asyncio.sleep(0.02)
                assert job["command"] == {"type": "viewport.capture", "frame": 32, "itemId": "smoke",
                                          "layerId": "form1", "maxWidth": 960}
                completion = client.post(f"/commands/{job['id']}/complete",
                                         json={"clientId": "ui", "lease": job["lease"],
                                               "result": {"ok": True, "data": capture}})
                assert completion.status_code == 200, completion.text[:300]
                result = await asyncio.wait_for(task, 5)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            assert result["ok"] is True and all(result[key] == value for key, value in capture.items())
            path = Path(result["path"])
            assert path.parent == store.root / "captures" and re.fullmatch(r"frame_032_[0-9a-f]{8}\.png", path.name)
            assert path.read_bytes() == png
            with Image.open(path) as image:
                assert image.format == "PNG" and image.size == dimensions
                image.verify()

        asyncio.run(capture_and_ack())
        queued = asyncio.run(mcp_call(server, "capture_viewport_frame", wait_seconds=0))
        assert queued["status"] == "queued"
        assert asyncio.run(mcp_call(server, "command_status", command_id=queued["id"])) == queued


@pytest.mark.parametrize("url", [
    "data:image/jpeg;base64,abcd", "data:image/png;base64,@@@@", "data:image/png;base64,iVBORw0KGgo=",
])
def test_invalid_capture_leaves_no_artifact(tmp_path, url):
    store = Store(tmp_path)
    with pytest.raises(Problem) as invalid:
        frame_notes.save_viewport_capture(store, url, frame=0)
    assert invalid.value.status == 422
    assert not list((store.root / "captures").glob("*"))


def test_capture_over_8_mib_leaves_no_artifact(tmp_path):
    store = Store(tmp_path)
    png, url = make_capture_png((1920, 1200), "RGBA")
    assert len(png) > 8 * 1024 * 1024
    with pytest.raises(Problem) as too_large:
        frame_notes.save_viewport_capture(store, url, frame=0)
    assert too_large.value.status == 413
    assert not list((store.root / "captures").glob("*"))


def test_large_screenshot_acknowledgement_limit_is_capture_specific(tmp_path):
    store = Store(tmp_path)
    width, height = 1920, 1200
    png, url = make_capture_png((width, height))
    assert 6 * 1024 * 1024 < len(png) < 8 * 1024 * 1024 < len(url)
    path = frame_notes.save_viewport_capture(store, url, frame=15)
    assert path.stat().st_size == len(png)
    receipt = {"ok": True, "data": {"frame": 15, "width": width, "height": height, "imageDataUrl": url}}

    store.submit("capture", {"type": "viewport.capture", "frame": 15, "maxWidth": width})
    claim = store.claim("ui")
    ack = store.ack(claim["id"], "ui", claim["lease"], receipt)
    assert ack["status"] == "succeeded"
    assert len(store.job("capture")["result"]["data"]["imageDataUrl"]) == len(url)

    store.submit("read", {"type": "workspace.read"})
    claim = store.claim("ui")
    with pytest.raises(Problem) as too_large:
        store.ack(claim["id"], "ui", claim["lease"], receipt)
    assert too_large.value.status == 413
    pending = store.job("read")
    assert pending["status"] == "dispatched" and pending["result"] is None
