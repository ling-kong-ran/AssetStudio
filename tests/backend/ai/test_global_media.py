"""Offline contracts: no external provider, CLI invocation or user data."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import short_film
from core_daemon import (
    ai, agent_model_jobs, live_turns, media, run_program, turnaround_draw, vfx_textures,
)
from core_daemon.ai import Outside, agent_pictures, channels, image_channels, net, programs
from core_daemon.ai.flow import config, editor, provider
from core_daemon.ai.pictures import Film
from core_daemon.ai.work import Helper
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Store, Problem
from core_daemon.workflow import pictures
from core_daemon.workflow.graphs import motion
from core_daemon.workflow.motion_steps import steps
from core_daemon.workflow.records import Records
from image_channel import one
from other_programs import installed
from places import ROOT


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.mark.parametrize("scope", ["model_3d", "ui", "scene", "vfx", "motion"])
def test_every_workshop_reaches_the_same_providers_once(store, monkeypatch, scope):
    server = create_compact_mcp(store)
    turn, _ = live_turns.create("media test", store=store, scope=scope, cli="codex")
    records = Records(store)
    records.put_setting(config.KEY, config.Preferences().model_dump())
    records.put_setting(config.KEY + ".connected", True)
    calls = []
    fixture = ROOT / "build" / "icon.png"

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
        live_turns.cancel(turn["id"])


def test_a_call_that_was_cut_off_goes_on_and_a_finished_one_is_not_made_twice(store, monkeypatch):
    monkeypatch.setattr(live_turns, "get", lambda *_: {"status": "running", "scope": "motion", "retryCount": 0})
    events, calls = [], []
    monkeypatch.setattr(live_turns, "append_event", lambda *args: events.append(args))

    def fetch(ctx, prompt, *, seconds, task, references):
        receipt = provider.Receipt(ctx, editor.MediaRequest("video", prompt, "veo-3.1-lite",
                                                           "16:9", "720p", seconds=seconds), task)
        calls.append((task, prompt, seconds))
        ctx.log("probe")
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
    output = media.workshop(store, caller, "video", "original", seconds=4)
    assert calls == [(calls[0][0], "original", 4)] * 2, "Flow is asked for what it has of the same request"
    assert media.workshop(store, caller, "video", "original", seconds=4) == output and len(calls) == 2
    assert [e[-1] for e in events] == ["probe","probe"]
    # Other words, another length and another turn each ask for another video, and nothing is refused.
    for turn, prompt, seconds in (("motion-a", "other words", 4), ("motion-a", "original", 8), ("motion-b", "original", 4)):
        with pytest.raises(InterruptedError):
            media.workshop(store, dict(caller, turnId=turn), "video", prompt, seconds=seconds)
    assert len({task for task, _, _ in calls}) == 4


def test_a_retried_turn_is_handed_what_the_first_session_made_and_what_it_still_waits_for(store, tmp_path, monkeypatch):
    """The session of a retry is a new one. In its own words it would order both videos again."""
    submitted, found = [], []

    def render(ctx, prompt, *, seconds, task, references):
        receipt = provider.Receipt(ctx, editor.MediaRequest("video", prompt, "veo-3.1-lite", "16:9", "720p", seconds=seconds), task)
        if receipt.read():
            found.append(prompt)
        else:
            receipt.set(status="intent", intent=12)
            submitted.append(prompt)
            if prompt.startswith("a kick"):
                raise Problem(503, "outcome unknown", code="FLOW_OUTCOME_UNKNOWN")
        return SimpleNamespace(path=tmp_path / f"{len(submitted)}{len(found)}.mp4", details={"provider": "google_flow", "model": "veo-3.1-lite"})

    monkeypatch.setattr(provider, "video", render)
    installed(monkeypatch, "codex")
    told = []
    monkeypatch.setattr(run_program, "run", lambda cmd, *, stdin_bytes, **_: told.append(stdin_bytes.decode()) or (
        0, b'{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}', b"", False))
    turn, _ = live_turns.create("two videos", store=store, scope="motion", cli="codex", retry_spec={"kind": "workflow"})
    caller = {"turnId": turn["id"], "scope": "motion"}
    made = media.workshop(store, caller, "video", "a jump, seen from the side ", seconds=4)
    with pytest.raises(Problem, match="outcome unknown"):
        media.workshop(store, caller, "video", " a kick\nwith \"both\" feet", seconds=8)
    live_turns.finish(turn["id"], status="failed", error="the CLI ended")
    live_turns._TURNS.clear()  # the app was started again in between
    live_turns.reopen(store, turn["id"])
    ai.run_agent(ai.Outside(store, program="codex"), "make them", scope="motion", native_skills=False, folder=tmp_path / "job", turn=turn["id"])
    finished, waiting = [line for line in told[0].splitlines() if "studio_media" in line and line.startswith("- ")][:2]
    assert finished.startswith("- Finished") and made["path"] in finished and "a jump" in finished
    assert waiting.startswith("- Unfinished")
    call, _ = json.JSONDecoder().raw_decode(waiting[waiting.index("{"):])
    assert call == {"kind": "video", "prompt": 'a kick\nwith "both" feet', "seconds": 8}
    media.workshop(store, caller, **call)
    assert found == [call["prompt"]] and len(submitted) == 2
    assert [row["path"] is None for row in live_turns.get(turn["id"])["mediaCalls"]] == [False, False]
    live_turns.cancel(turn["id"])


def test_a_picture_and_a_video_are_made_after_what_the_session_has(store, monkeypatch, tmp_path):
    """Uploaded, captured or made by the tool itself a moment ago: the model that draws or films gets the picture."""
    monkeypatch.setattr(live_turns, "get", lambda *_: {"status": "running", "scope": "vfx", "retryCount": 0})
    monkeypatch.setattr(live_turns, "append_event", lambda *_: None)
    given = []

    def make(kind):
        def made(ctx, prompt, *, task, references=(), **_):
            given.append((kind, [Image.open(path).size for path in references]))
            path = tmp_path / f"{len(given)}.png"
            Image.new("RGB", (40 + len(given), 40), "#203040").save(path)
            return SimpleNamespace(path=path, warning=None, details={"provider": "p", "model": "m", "credits": 0})
        return made

    monkeypatch.setattr(ai, "draw", make("image"))
    monkeypatch.setattr(ai, "film", make("video"))

    def picture(*parts, side):
        path = store.root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (side, 30), "#405060").save(path)
        return {"path": str(path)}

    caller = {"turnId": "a", "scope": "vfx"}
    uploaded, capture = picture("exports", "agent_attachments", "a.png", side=31), picture("captures", "view.png", side=32)
    first = media.workshop(store, caller, "image", "a wave", attachments=[uploaded, capture])
    media.workshop(store, caller, "video", "the wave breaks", seconds=4, attachments=[{"path": first["path"]}])
    assert given == [("image", [(31, 30), (32, 30)]), ("video", [(41, 40)])]
    media.workshop(store, caller, "video", "the wave breaks", seconds=4, attachments=[capture])
    assert given[-1] == ("video", [(32, 30)]), "after another picture it is another video"
    film = short_film.write(store.exports / "agent_attachments" / "b.mp4")
    outside = tmp_path / "secret.png"
    Image.new("RGB", (9, 9)).save(outside)
    for wrong, says in (([{"path": str(outside)}], "secret.png"), ([{"path": str(film)}], "moments"), (["a.png"], "a list of"), ([{}], "attachments")):
        with pytest.raises(Problem, match=says) as refused:
            media.workshop(store, caller, "video", "the wave breaks", seconds=4, attachments=wrong)
        assert refused.value.status == 422
    assert len(given) == 3


def test_media_not_available_to_remote_cross_scope_or_unscoped_clients(store):
    server = create_compact_mcp(store)
    turn, _ = live_turns.create("test", store=store, scope="ui")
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
    live_turns.cancel(turn["id"])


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
    assert channels.get_active_image_config(store) is None


def test_generated_video_is_forwarded_to_existing_motion_source(store, monkeypatch):
    ctx = SimpleNamespace(store=store)
    monkeypatch.setattr(steps, "_ctx", lambda:ctx)
    calls = []
    def clip(ctx, prompt, **opts):
        calls.append(opts)
        return Film(Path("reference.mp4"), Helper("channel", "google_flow", "Google Flow", "m"), {"credits":5})
    monkeypatch.setattr(ai, "film", clip)
    monkeypatch.setattr(steps, "_from_video", lambda ctx,s:{"motion":{"source":s["videoPath"]}})
    monkeypatch.setattr("core_daemon.blender.executable", lambda store=None: "blender")
    shown = {"mannequin":"female"}
    state = motion.prepare(store, {"videoPrompt":"vault over a box", "seconds":4, **shown})
    result = steps.source(state)
    assert result["motion"]["source"] == "reference.mp4" and result["videoMedia"]["credits"] == 5
    assert calls == [{"seconds":4,"task":"motion-reference","references":[]}]
    # A picture of the performer reaches the video model itself. With a video there is nothing to generate.
    short_film.write(store.root / "agent_attachments" / "vault.mp4")
    Image.new("RGB", (31, 20), "#304050").save(store.root / "agent_attachments" / "box.png")
    def sent(name, kind):
        return [{"id": name, "kind": kind, "name": name, "path": str(store.root / "agent_attachments" / name)}]
    steps.source(motion.prepare(store, {"videoPrompt":"vault over a box", "attachments":sent("box.png", "image"), **shown}))
    (seen,) = calls[1]["references"]
    assert Image.open(seen).size == (31, 20)
    with pytest.raises(Problem, match="videoPath"):
        motion.prepare(store, {"videoPrompt":"vault", "attachments":sent("vault.mp4", "video"), **shown})
    for extra in ({"seconds":7}, {"prompt":"walk"}, {"videoPath":"manual.mp4"}):
        with pytest.raises(Problem):
            motion.prepare(store, {"videoPrompt":"vault", **shown, **extra})


def test_global_choice_blocks_legacy_texture_key(store, monkeypatch, agent_draws):
    Records(store).put_setting(config.KEY, config.Preferences(imageSource="agent").model_dump())
    monkeypatch.setenv("VFX_IMAGE_API_KEY", "legacy-test")
    installed(monkeypatch, "codex")
    calls = []

    def unavailable(ctx, by, prompt, references):
        calls.append(prompt)
        raise Problem(503, "offline")

    monkeypatch.setattr(agent_pictures, "picture", unavailable)
    with pytest.raises(Problem, match="offline"):
        vfx_textures.generate_vfx_texture(store, prompt="test mask", grid=(4, 2))
    assert len(calls) == 1 and "test mask" in calls[0]


def draws(store, program=None):
    return ai.who(ai.Outside(store, program=program)).need("draws")


def test_the_chosen_channel_is_used_everywhere_and_a_missing_one_is_not_replaced(store, monkeypatch):
    providers = [{"id": key, "configured": True, "enabled": True, "shortName": key, "protocol": "openai_image", "capability": "image",
                  "model": f"model-{key}", "baseUrl": "https://api.example.invalid/v1", "imageSize": "", "toolInputs": {}}
                 for key in ("one", "two")]
    monkeypatch.setattr(channels, "list_ai_providers", lambda _s: {"activeLlm": None, "providers": list(providers)})
    monkeypatch.setattr(channels, "get_decrypted_key", lambda *_a: "secret-test-key")
    Records(store).put_setting(config.KEY + ".connected", True)
    app = FastAPI()
    app.include_router(config.router_for(store))
    client = TestClient(app)

    def choose(images: str, videos: str) -> None:
        assert client.put("/workflow/media/google-flow", json={"imageSource": images, "videoSource": videos}).status_code == 200

    # With nothing chosen, a connected Flow is used; a chosen channel wins over it, and Flow can be chosen back.
    assert draws(store).id == "google_flow"
    choose("two", "off")
    assert draws(store).id == "two" == channels.get_active_image_config(store)["id"] and draws(store).model == "model-two"
    assert "secret-test-key" not in str(config.status(store))
    choose("google_flow", "google_flow")
    assert draws(store).id == "google_flow"

    # A chosen channel that is gone fails when a picture is asked for; the page that only asks what is possible says so.
    choose("two", "auto")
    providers.pop()
    for ask in (lambda: one(store), lambda: channels.get_active_image_config(store), lambda: pictures.drawer(ai.Outside(store))):
        with pytest.raises(Problem) as err:
            ask()
        assert err.value.code == "MEDIA_SOURCE"
    caps = agent_model_jobs.capabilities(store)
    assert caps["componentImageAvailable"] is False and caps["componentImageError"]
    assert turnaround_draw.missing(store) == caps["componentImageError"], "the reason, not that there is none"


@pytest.mark.parametrize("protocol, channel", [
    (None, "any"), ("mcp_image", "mine"), ("openai_image", "mine"), ("gemini_image", "mine"), ("google_flow", "google_flow")])
def test_a_picture_channel_comes_before_the_agents_own_pictures(store, monkeypatch, agent_draws, protocol, channel):
    monkeypatch.setattr(programs, "resolve_cli", lambda store, cli=None: ("any", "any.exe"))
    monkeypatch.setattr(channels, "get_active_image_config", lambda store: {
        "id": "google_flow" if protocol == "google_flow" else "mine", "name": "", "model": "", "protocol": protocol} if protocol else None)
    assert draws(store).id == channel


def test_an_unknown_agent_or_picture_size_is_refused_before_anything_is_asked(store, monkeypatch, agent_draws):
    monkeypatch.setattr(channels, "get_active_image_config", lambda _s: None)
    with pytest.raises(Problem) as err:
        draws(store, "nonexistent_cli_xyz")
    assert err.value.code == "INVALID_AGENT_CLI"
    monkeypatch.setattr(net, "send", lambda *_a, **_k: pytest.fail("the size is checked before the request"))
    for size in ("bad_size", "abcxdef", "0x1024"):
        with pytest.raises(Problem) as err:
            image_channels.request(Outside(store), "gemini_image", "https://generativelanguage.googleapis.com", "fake-key", "gemini-2.5-flash-image",
                                   "red lantern", size=size)
        assert err.value.status == 422, size
