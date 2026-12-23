"""Offline contracts: no external provider, CLI invocation or user data."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core_daemon import agent_cli, ai_keys, media, component_sheets
from core_daemon.flow_media import config, provider
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Store, Problem
from core_daemon.workflow.graphs import motion, vfx
from core_daemon.workflow.motion_steps import steps
from core_daemon.workflow.records import Records


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.mark.parametrize("scope", ["model_3d", "ui", "scene", "vfx", "motion"])
def test_every_workshop_reaches_the_same_providers_once(store, monkeypatch, scope):
    server = create_compact_mcp(store)
    turn, _ = agent_cli.create_live_turn("media test", store=store, scope=scope, cli="codex")
    records = Records(store)
    records.put_setting(config.KEY, config.Preferences().model_dump())
    records.put_setting(config.KEY + ".connected", True)
    calls = []
    fixture = Path(__file__).parents[2] / "build" / "icon.png"

    def fake(kind):
        def render(store, prompt, **kw):
            calls.append((kind, kw["task"]))
            return SimpleNamespace(path=fixture, details={"provider":"google_flow","model":"test",
                                                         "credits":0 if kind == "image" else 6})
        return render

    monkeypatch.setattr(provider, "video", fake("video"))
    monkeypatch.setattr(provider, "image", fake("image"))
    token = MCP_CLIENT_INFO.set({"scope":scope, "turnId":turn["id"], "isRemote":False})
    try:
        assert "studio_media" in {t.name for t in asyncio.run(server.list_tools())}
        for kind in ("image", "video"):
            for _ in range(2):
                answer = asyncio.run(server.call_tool("studio_media", {"kind":kind,"prompt":"an aurora"}))
                blocks = answer[0] if isinstance(answer, tuple) else answer
                res = json.loads(blocks[0].text)
                assert res["ok"], res
                assert Path(res["data"]["path"]).is_file()
                assert res["data"]["provider"] == "google_flow"
        assert [c[0] for c in calls] == ["image", "video"]
        assert calls[0][1] != calls[1][1]
    finally:
        MCP_CLIENT_INFO.reset(token)
        agent_cli.cancel_live_turn(turn["id"])


def test_same_turn_recovers_original_video_even_when_cli_rephrases_it(store, monkeypatch):
    from core_daemon.flow_media import editor

    current = {"status":"running", "scope":"motion", "retryCount":0}
    monkeypatch.setattr(agent_cli, "get_live_turn", lambda *_: current)
    events = []
    monkeypatch.setattr(agent_cli, "append_turn_event", lambda *args: events.append(args))
    calls = []

    def fetch(store, prompt, *, seconds, task):
        receipt = provider.Receipt(store, editor.MediaRequest("video", prompt, "veo-3.1-lite",
                                                             "16:9", "720p", seconds=seconds), task)
        calls.append((task, prompt, seconds))
        receipt.log("probe")
        if not receipt.read():
            receipt.set(status="intent", intent=12)
            raise InterruptedError("download interrupted")
        assert receipt.data["intent"] == 12
        return SimpleNamespace(path=store.root / "source.mp4", details={
            "provider":"google_flow", "model":"veo-3.1-lite", "credits":5})

    monkeypatch.setattr(provider, "video", fetch)
    caller = {"turnId":"motion-a", "scope":"motion"}
    with pytest.raises(InterruptedError):
        media.workshop(store, caller, "video", "original", seconds=4)
    assert media.active_turn.get() is None
    with pytest.raises(Problem) as exc:
        media.workshop(store, caller, "video", "accidental new request", seconds=8)
    assert exc.value.code == "MEDIA_REQUEST_CHANGED"
    current["retryCount"] += 1
    output = media.workshop(store, caller, "video", "paraphrase", seconds=6)
    assert media.workshop(store, caller, "video", "paraphrase", seconds=6) == output
    assert calls == [(calls[0][0], "original", 4)] * 2
    assert [e[-1] for e in events] == ["probe","probe"] and media.active_turn.get() is None
    current["retryCount"] += 1
    assert media.workshop(store, caller, "video", "different rewrite") == output
    assert len(calls) == 2
    # A new explicit turn can request another result, even for the exact same prompt.
    with pytest.raises(InterruptedError):
        media.workshop(store, dict(caller, turnId="motion-b"), "video", "original", seconds=4)
    assert calls[-1][0] != calls[0][0]


def test_media_not_available_to_remote_cross_scope_or_unscoped_clients(store):
    server = create_compact_mcp(store)
    turn, _ = agent_cli.create_live_turn("test", store=store, scope="ui")
    for extra in ({"isRemote": True}, {"scope":"sfx"}, {"turnId":None}, {"scope":"all"}, {"scope":"scene"}):
        caller = {"turnId":turn["id"], "scope":"ui", **extra}
        token = MCP_CLIENT_INFO.set(caller)
        try:
            if caller["scope"] != "scene":
                assert "studio_media" not in {t.name for t in asyncio.run(server.list_tools())}
            with pytest.raises(Problem) as err:
                media.workshop(store, caller, "video", "test")
            assert err.value.status == 403
        finally:
            MCP_CLIENT_INFO.reset(token)
    agent_cli.cancel_live_turn(turn["id"])


def test_migration_and_automatic_login_do_not_change_explicit_choices(store):
    rec = Records(store)
    rec.put_setting(config.KEY, {"images":False, "videos":False, "creditLimit":0})
    rec.put_setting(config.KEY+".connected", True)
    cfg = config.preferences(store)
    assert not cfg.images and not cfg.videos and "creditLimit" not in cfg.model_dump()
    assert not {"images","videos"}.intersection(config.status(store)["settings"])
    rec.put_setting(config.KEY, config.Preferences(imageSource="agent", creditLimit=0).model_dump())
    assert config.preferences(store).videos and not config.preferences(store).images
    assert "creditLimit" not in config.preferences(store).model_dump()
    assert ai_keys.get_active_image_config(store) is None


def test_configured_provider_id_is_shared_and_unavailable_does_not_fall_through(store,monkeypatch):
    providers = [{"id":k, "configured":True, "enabled":True, "shortName":k, "protocol":"mcp_image",
                  "capability":"image", "model":"test","baseUrl":"local", "imageSize":""} for k in ("one","two")]
    monkeypatch.setattr(ai_keys, "list_ai_providers", lambda store:{"providers":providers})
    monkeypatch.setattr(ai_keys, "get_decrypted_key", lambda *args:"test-private")
    rec = Records(store)
    rec.put_setting(config.KEY, config.Preferences(imageSource="two").model_dump())
    assert ai_keys.get_active_image_config(store)["id"] == "two"
    assert "two" in component_sheets.resolve_image_backend(store)["model"]
    assert vfx.prepare(store, {"prompt":"rain"})["mediaChannel"] == "image_channel"
    assert "test-private" not in str(config.status(store))
    providers.pop()
    with pytest.raises(Problem):
        ai_keys.get_active_image_config(store)
    with pytest.raises(Problem):
        component_sheets.resolve_image_backend(store)


def test_generated_video_is_forwarded_to_existing_motion_source(store, monkeypatch):
    ctx = SimpleNamespace(store=store)
    monkeypatch.setattr(steps, "_ctx", lambda:ctx)
    calls = []
    def clip(store, prompt, **opts):
        calls.append(opts)
        return {"path":"reference.mp4", "media":{"credits":5}}
    monkeypatch.setattr(media, "video", clip)
    monkeypatch.setattr(steps, "_from_video", lambda ctx,s:{"motion":{"source":s["videoPath"]}})
    state = motion.prepare(store, {"videoPrompt":"vault over a box", "seconds":4})
    result = steps.source(state)
    assert result["motion"]["source"] == "reference.mp4" and result["videoMedia"]["credits"] == 5
    assert calls == [{"seconds":4,"task":"motion-reference"}]
    for extra in ({"seconds":7}, {"prompt":"walk"}, {"videoPath":"manual.mp4"}):
        with pytest.raises(Problem):
            motion.prepare(store, {"videoPrompt":"vault", **extra})


def test_global_choice_blocks_legacy_texture_key(store, monkeypatch):
    from core_daemon import vfx_textures
    Records(store).put_setting(config.KEY, config.Preferences(imageSource="agent").model_dump())
    monkeypatch.setenv("VFX_IMAGE_API_KEY", "legacy-test")
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(args[1])
        raise Problem(503, "offline")

    monkeypatch.setattr(media, "configured_image", unavailable)
    with pytest.raises(Problem, match="offline"):
        vfx_textures.generate_vfx_texture(store, prompt="test mask", grid=(4, 2))
    assert len(calls) == 1 and "test mask" in calls[0]


def test_switching_between_flow_and_byok_channels_and_missing_provider_capabilities(store, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from core_daemon import agent_model_jobs, turnaround_draw

    providers = [{
        "id": "byok_img", "configured": True, "enabled": True, "shortName": "BYOK Image",
        "protocol": "openai_image", "capability": "image", "model": "gpt-image-1",
        "baseUrl": "https://api.example.invalid/v1", "imageSize": "",
    }]
    monkeypatch.setattr(ai_keys, "list_ai_providers", lambda _s: {"providers": list(providers)})
    monkeypatch.setattr(ai_keys, "get_decrypted_key", lambda *_a: "secret-test-key")
    Records(store).put_setting(config.KEY + ".connected", True)

    app = FastAPI()
    app.include_router(config.router_for(store))
    client = TestClient(app)

    # Default auto with connected Flow routes to google_flow.
    assert media.image_route(store, allow_agent=False) == "google_flow"

    # Explicitly switching to BYOK channel selects image_channel even while Flow is connected.
    resp = client.put("/workflow/media/google-flow", json={"imageSource": "byok_img", "videoSource": "off"})
    assert resp.status_code == 200
    assert media.image_route(store, allow_agent=False) == "image_channel"
    assert ai_keys.get_active_image_config(store)["id"] == "byok_img"

    # Switching back to google_flow selects Flow without touching BYOK.
    resp = client.put("/workflow/media/google-flow", json={"imageSource": "google_flow", "videoSource": "google_flow"})
    assert resp.status_code == 200
    assert media.image_route(store, allow_agent=False) == "google_flow"

    # Switching to BYOK and then removing that provider fails loudly on generation (no silent fallback)
    # while read-only capabilities probes report unavailable cleanly instead of raising 422.
    assert client.put("/workflow/media/google-flow", json={"imageSource": "byok_img", "videoSource": "auto"}).status_code == 200
    providers.clear()
    with pytest.raises(Problem) as exc:
        media.configured_image(store, "draw a crate")
    assert exc.value.code == "MEDIA_SOURCE"
    caps = agent_model_jobs.capabilities(store)
    assert caps["componentImageAvailable"] is False
    assert caps["componentImageError"]
    assert turnaround_draw.available(store) is False
