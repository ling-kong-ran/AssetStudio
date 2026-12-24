"""The size a picture is asked for: set at the channel, asked for once, and said when something smaller comes back.

Nothing leaves this computer: the functions that send a request are replaced.
"""
import base64
import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import ai_keys, component_sheets, concept_drafts, concept_guide, media, turnaround_draw, vfx_textures
from core_daemon.api import create_app
from core_daemon.store import Problem, Store

from _workflow_model3d_helpers import fake_sheet_png
from test_workflow_model3d_graph import _parts, _settled, _wait, concept, flow  # noqa: F401  (concept, flow: fixtures)


def picture(side):
    out = io.BytesIO()
    Image.new("RGB", (side, side), "#5080a0").save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.fixture
def provider(monkeypatch):
    """An image service that notes the size of every request. `refuses`: sizes it answers with an error; `draws`: the side
    of what it sends back; `makes`: that picture."""
    seen = SimpleNamespace(sizes=[], refuses=(), draws=None, status=400, makes=picture)

    def answer(size, made):
        seen.sizes.append(size)
        if size in seen.refuses:
            return seen.status, {}, "Invalid value: size is not supported by this model"
        return 200, made(seen.makes(seen.draws or int(size.split("x")[0]))), ""

    def post(url, body, headers, timeout=0):
        if "generationConfig" in body:
            tier = body["generationConfig"].get("imageConfig", {}).get("imageSize", "1K")
            side = {"1K": 1024, "2K": 2048, "4K": 4096}[tier]
            return answer(f"{side}x{side}", lambda data: {"candidates": [{"content": {"parts": [{"inlineData": {"data": data}}]}}]})
        return answer(body["size"], lambda data: {"data": [{"b64_json": data}]})

    class Client:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def post(self, url, headers, data, files):
            status, parsed, text = answer(data["size"], lambda made: {"data": [{"b64_json": made}]})
            return SimpleNamespace(status_code=status, text=text, json=lambda: parsed)

    monkeypatch.setattr(ai_keys, "_http_post_json", post)
    monkeypatch.setattr(ai_keys.httpx, "Client", Client)
    return seen


def channel(store, protocol="openai_image", **settings):
    ai_keys.configure_ai_provider(store, "own", enabled=True, api_key="sk-test", capability="image", protocol=protocol,
                                  base_url="https://images.example.invalid/v1", model="painter", name="Own", **settings)


def turn(store, monkeypatch):
    said = []
    ctx = media._Turn(store, "turn", "digest")
    monkeypatch.setattr(ctx, "log", said.append)
    return ctx, said


def test_the_setting_is_kept_with_the_channel_and_only_known_sizes_are_taken(store):
    with TestClient(create_app(store, "tok"), client=("127.0.0.1", 5000)) as client:
        client.headers["Authorization"] = "Bearer tok"

        def save(**body):
            return client.post("/production/ai/keys", json={"providerId": "own", "capability": "image", "protocol": "openai_image",
                                                            "baseUrl": "https://images.example.invalid/v1", "apiKey": "sk-test",
                                                            "model": "painter", "enabled": True, **body})

        def saved():
            listed = client.get("/production/ai/keys").json()
            assert listed["imageSizes"] == ["1024x1024", "2048x2048", "4096x4096"]
            return next(p for p in listed["providers"] if p["id"] == "own")["imageSize"]

        assert save().status_code == 200 and saved() == ""
        assert media.preferred_image_size(ai_keys.get_active_image_config(store)) == "2048x2048", "the default of such a channel"
        assert save(imageSize="1024x1024").status_code == 200 and saved() == "1024x1024"
        assert media.preferred_image_size(ai_keys.get_active_image_config(store)) == "1024x1024"
        refused = save(imageSize="1000x1000", model="another")
        assert refused.status_code == 422
        assert all(size in refused.text for size in ("1000x1000", "1024x1024", "2048x2048", "4096x4096"))
        kept = next(p for p in client.get("/production/ai/keys").json()["providers"] if p["id"] == "own")
        assert (kept["imageSize"], kept["model"]) == ("1024x1024", "painter"), "a refused save changes nothing"
        assert save().status_code == 200 and saved() == "1024x1024", "a save that does not mention it keeps it"
        assert save(imageSize="").status_code == 200 and saved() == ""


@pytest.mark.parametrize("size", ["1024x1024", "4096x4096"])
def test_every_picture_is_asked_for_at_the_size_of_the_channel(store, provider, tmp_path, monkeypatch, size):
    provider.draws = 1024
    channel(store, image_size=size)
    source = tmp_path / "concept.png"
    Image.new("RGB", (300, 300), "white").save(source)
    monkeypatch.setattr(concept_guide, "check", lambda *a, **k: {"ok": True, "findings": []})
    ctx, _ = turn(store, monkeypatch)

    media.image(ctx, "a crate", (), "plain")
    media.image(ctx, "a crate", (source,), "with a reference")
    vfx_textures.generate_vfx_texture(store, prompt="a crack")
    turnaround_draw.draw(store, source, "four views", tmp_path / "sheet.png", None, lambda asked, drawn: None)
    draft = concept_drafts.propose(store, description="a crate")
    concept_drafts.another(store, draft["id"])
    before = len(provider.sizes)
    component_sheets._redraw_via_channel(store, {"source": "channel_redraw", "model": "painter"}, source, tmp_path / "part.png",
                                         "one part", 1, isolate="the lid")
    assert before == 6 and len(provider.sizes) - before == 2, "a part taken out of the whole is drawn alone first, then as a sheet"
    assert set(provider.sizes) == {size}


@pytest.mark.parametrize("protocol", ["openai_image", "gemini_image"])
def test_a_size_the_provider_refuses_is_asked_for_once_and_the_retry_uses_the_new_setting(store, provider, monkeypatch, protocol):
    provider.refuses = ("2048x2048",)
    channel(store, protocol)
    ctx, said = turn(store, monkeypatch)
    with pytest.raises(Problem) as stopped:
        media.image(ctx, "a crate", (), "one")
    assert provider.sizes == ["2048x2048"], "no second request at another size"
    assert stopped.value.status == 400
    for part in ("2048 × 2048", "AI 模型与密钥", "size is not supported by this model"):
        assert part in str(stopped.value)
    ai_keys.configure_ai_provider(store, "own", image_size="1024x1024")
    drawn = media.image(ctx, "a crate", (), "one")
    assert provider.sizes == ["2048x2048", "1024x1024"] and not drawn["warning"] and not said
    with Image.open(drawn["path"]) as made:
        assert made.size == (1024, 1024)


def test_an_unattended_run_stops_at_the_sheet_and_asks_once_more_at_the_new_size(flow, store, provider):
    provider.refuses = ("2048x2048",)
    provider.makes = lambda side: base64.b64encode(fake_sheet_png([1, 1, 1], n=side)).decode()  # four views, one in each quarter
    channel(store)
    runtime, rid = flow(draw=None)
    stopped = _wait(runtime, rid, _settled)
    assert stopped["status"] == "failed" and not _parts(runtime, rid, "build"), "nothing is built without its sheet"
    sheets_ = _parts(runtime, rid, "sheet")
    assert {part["status"] for part in sheets_.values()} == {"failed"}
    for part in sheets_.values():
        assert all(text in part["error"] for text in ("2048 × 2048", "AI 模型与密钥", "size is not supported by this model"))
    assert provider.sizes == ["2048x2048"] * 2, "one request for each of the two sheets"
    ai_keys.configure_ai_provider(store, "own", image_size="1024x1024")
    runtime.recover(rid)
    done = _wait(runtime, rid, _settled)
    assert done["status"] == "completed", done["error"]
    assert provider.sizes == ["2048x2048"] * 2 + ["1024x1024"] * 2


def test_the_size_is_not_blamed_for_a_missing_login(store, provider, monkeypatch):
    provider.refuses, provider.status = ("2048x2048",), 401
    channel(store)
    with pytest.raises(Problem) as stopped:
        media.configured_image(store, "a crate")
    assert stopped.value.status == 401 and "2048" not in str(stopped.value)


def test_a_smaller_picture_than_asked_for_is_kept_and_said_once(store, provider, monkeypatch, tmp_path):
    provider.draws = 700
    channel(store)
    source = tmp_path / "concept.png"
    Image.new("RGB", (300, 300), "white").save(source)
    ctx, said = turn(store, monkeypatch)
    shown = SimpleNamespace(doubt=lambda doubt: said.append(doubt["what"]), marked=lambda key: bool(said), mark=lambda key: None)
    for _ in range(2):
        drawn = media.image(ctx, "a crate", (), "one")
        media.tell(shown, "one", drawn["warning"])
    assert len(provider.sizes) == 1 and said == [drawn["warning"]]
    assert "700 × 700" in said[0] and "2048 × 2048" in said[0] and "AI 模型与密钥" in said[0]

    assert turnaround_draw.draw(store, source, "four views", tmp_path / "sheet.png", None, lambda asked, drawn: None) == said[0]
    assert vfx_textures.generate_vfx_texture(store, prompt="a crack")["warning"] == said[0]
    found = concept_drafts.propose(store, description="a crate")["candidates"][0]["check"]
    assert not found["ok"] and found["findings"][0]["message"] == said[0]


def test_a_pattern_that_loses_nothing_is_not_reported(store, provider):
    """An effect uses its patterns at 1024: a provider that drew 1024 for 2048 delivered all of it."""
    provider.draws = 1024
    channel(store)
    assert "warning" not in vfx_textures.generate_vfx_texture(store, prompt="a crack")


def test_a_picture_of_the_asked_size_is_no_reason_for_a_warning(store, provider):
    channel(store)
    assert "warning" not in media.configured_image(store, "a crate")
