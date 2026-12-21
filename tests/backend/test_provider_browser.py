import asyncio
import base64
import json
from pathlib import Path

from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store


def provider_browser(server, **args):
    res = asyncio.run(server.call_tool("provider_browser", args))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


def test_provider_browser_routes_to_provider_consumer_only(tmp_path: Path):
    store = Store(tmp_path)
    store.submit("bu-1", {"type": "provider.browser", "provider": "tripo", "action": "open"})

    assert store.claim("ui-client", consumer="workspace") is None
    claimed = store.claim("desktop-provider", consumer="provider")
    assert claimed is not None
    assert claimed["id"] == "bu-1"
    assert claimed["command"]["action"] == "open"


def test_provider_browser_snapshot_archives_screenshot(tmp_path: Path):
    store = Store(tmp_path)
    mcp = create_compact_mcp(store)

    fake_jpg = b"\xff\xd8\xff\xe0FAKEJPEG"
    encoded = base64.b64encode(fake_jpg).decode("ascii")

    async def run():
        async def desktop_responder():
            for _ in range(40):
                job = store.claim("desktop-bu", consumer="provider")
                if job:
                    store.ack(job["id"], "desktop-bu", job["lease"], {
                        "ok": True,
                        "url": "https://studio.tripo3d.ai/home",
                        "title": "Tripo Studio",
                        "elements": [{"index": 0, "tag": "input", "type": "file"}],
                        "textSummary": "输入图片，一键生成 3D 模型",
                        "screenshotBase64": encoded,
                        "screenshotMime": "image/jpeg",
                        "recentAssets": [],
                    })
                    return
                await asyncio.sleep(0.03)

        worker = asyncio.create_task(desktop_responder())
        result = await mcp.call_tool("provider_browser", {
            "action": "snapshot", "provider": "tripo", "params": {"waitSeconds": 4.0}})
        await worker
        return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)

    envelope = asyncio.run(run())
    assert envelope["ok"] is True, envelope
    result = envelope["data"]
    assert result["ok"] is True
    assert "screenshotBase64" not in result
    shot = Path(result["screenshotPath"])
    assert shot.is_file()
    assert shot.read_bytes() == fake_jpg
    assert result["elements"][0]["tag"] == "input"


def test_provider_browser_act_validates_upload_and_tripo_image_path(tmp_path: Path):
    store = Store(tmp_path)
    mcp = create_compact_mcp(store)

    missing = provider_browser(mcp, action="act", provider="tripo", browser_action="upload",
                               file_path=str(tmp_path / "missing.png"), params={"waitSeconds": 0.1})
    assert missing["ok"] is False and "not found" in json.dumps(missing)
    assert store.claim("desktop-provider", consumer="provider") is None

    # An upload source must be in a job directory or the asset store (see test_agent_provider_upload).
    img = store.exports / "ref.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    out = provider_browser(mcp, action="generate_web", provider="tripo", prompt="", file_path=str(img),
                           params={"waitSeconds": 0.05})
    assert out["ok"] is True, out
    assert out["data"]["job"]["status"] == "queued"
    claimed = store.claim("desktop-provider", consumer="provider")
    assert claimed["command"]["type"] == "provider.automate"
    assert claimed["command"]["imagePath"] == str(img.resolve())
