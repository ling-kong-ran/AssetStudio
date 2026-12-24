"""What the person set up is what is used: the tool of a picture server, the model of a service, a channel that is switched on.
Nothing else is taken because its name looks right or because it is the first one there."""
import io
import json
import socket
import subprocess
import sys
import time
from urllib import request as url_request

import httpx
import pytest
from PIL import Image

from core_daemon import ai_keys, blueprint_vision, media, providers
from core_daemon.store import Problem, Store

SERVER = '''
import base64, io, json, sys
from pathlib import Path
from mcp.server.fastmcp import FastMCP
from PIL import Image

server, log = FastMCP("painter", port=int(sys.argv[2])), Path(sys.argv[1])

def drawn(name, **asked):
    log.write_text(json.dumps({"tool": name, **asked}))
    out = io.BytesIO()
    Image.new("RGB", (2048, 2048), "#5080a0").save(out, "PNG")
    return json.dumps({"imageBase64": base64.b64encode(out.getvalue()).decode()})

@server.tool()
def render_image(prompt: str, size: str) -> str:
    return drawn("render_image", prompt=prompt)

@server.tool()
def sketch(prompt: str, size: str, reference_images: list[str]) -> str:
    return drawn("sketch", prompt=prompt, references=len(reference_images))

@server.tool()
def broken(prompt: str) -> str:
    raise ValueError("4K is not possible")

server.run(transport="streamable-http")
'''


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.fixture
def painter(store, tmp_path):
    """A picture server with the tools `render_image`, which takes no references, and `sketch`. `painter(tool)` chooses one in the
    settings; what it was asked for is in the file it returns."""
    script, log = tmp_path / "server.py", tmp_path / "asked.json"
    script.write_text(SERVER)
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]

    def choose(tool):
        ai_keys.configure_ai_provider(store, "mcp_image", base_url=f"http://127.0.0.1:{port}/mcp", model=tool, enabled=True)
        return log

    with subprocess.Popen([sys.executable, str(script), str(log), str(port)], stderr=subprocess.DEVNULL) as server:
        try:
            for _ in range(300):
                assert server.poll() is None, "the picture server did not start"
                with socket.socket() as probe:
                    if probe.connect_ex(("127.0.0.1", port)) == 0:
                        break
                time.sleep(0.1)
            yield choose
        finally:
            server.kill()


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "reference.png"
    Image.new("RGB", (64, 64), "white").save(path)
    return path


def test_the_chosen_tool_draws(store, painter, reference):
    log = painter("sketch")
    assert Image.open(io.BytesIO(media.configured_image(store, "a crate", [reference])["imageBytes"])).size == (2048, 2048)
    assert json.loads(log.read_text()) == {"tool": "sketch", "prompt": "a crate", "references": 1}


def test_a_tool_that_is_not_there_is_not_replaced_by_one_that_sounds_right(store, painter):
    log = painter("generate_image")
    with pytest.raises(Problem, match="没有叫「generate_image」的工具.*render_image, sketch, broken") as stopped:
        media.configured_image(store, "a crate")
    assert not log.exists() and stopped.value.media_not_submitted, "nothing was made, so nobody is asked about paying again"


def test_a_reference_is_not_dropped_when_the_tool_takes_none(store, painter, reference):
    log = painter("render_image")
    with pytest.raises(Problem, match="「render_image」不收参考图") as stopped:
        media.configured_image(store, "a crate", [reference])
    assert not log.exists() and stopped.value.media_not_submitted
    assert media.configured_image(store, "a crate")["imageBytes"]


def test_a_tool_that_refuses_is_heard_and_a_server_that_is_not_there_drew_nothing(store, painter):
    painter("broken")
    with pytest.raises(Problem, match="生图 MCP 工具返回错误.*4K is not possible") as stopped:
        media.configured_image(store, "a crate")
    assert not stopped.value.media_not_submitted, "it may have drawn before it failed"
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    ai_keys.configure_ai_provider(store, "mcp_image", base_url=f"http://127.0.0.1:{port}/mcp")
    with pytest.raises(httpx.ConnectError) as away:
        media.configured_image(store, "a crate")
    assert away.value.media_not_submitted


def test_a_channel_that_is_switched_off_draws_nothing(store):
    ai_keys.configure_ai_provider(store, "own", enabled=False, api_key="sk-test", capability="image", protocol="openai_image", name="Own",
                                  base_url="https://own.example.invalid/v1", model="painter")
    assert ai_keys.get_active_image_config(store) is None and not ai_keys.is_image_generation_configured(store)
    ai_keys.configure_ai_provider(store, "own", enabled=True)
    assert ai_keys.get_active_image_config(store)["id"] == "own"


@pytest.fixture
def ollama(monkeypatch):
    """`ollama(name=capabilities, …)`: the models that are installed. Returns whom a picture was shown to."""
    def install(**models):
        shown = []

        def answer(request, timeout=0):
            url, body = (request, None) if isinstance(request, str) else (request.full_url, json.loads(request.data))
            if url.endswith("/api/tags"):
                said = {"models": [{"name": name.replace("__", ":")} for name in models]}
            elif url.endswith("/api/show"):
                said = {"capabilities": models[body["model"].replace(":", "__")]}
            else:
                shown.append(body["model"])
                said = {"message": {"content": json.dumps({"criticScore": 90})}}
            return io.BytesIO(json.dumps(said).encode())

        monkeypatch.setattr(url_request, "urlopen", answer)
        return shown

    return install


def test_ollama_says_itself_which_model_sees_pictures(ollama, reference):
    """A name says nothing: `llava-notes` is a text model here, `house-model` sees."""
    shown = ollama(**{"llava-notes__latest": ["completion"], "house-model__7b": ["completion", "vision"]})
    found, _ = blueprint_vision._call_ollama_vlm_critic([reference])
    assert found["criticModel"] == "house-model:7b" and shown == ["house-model:7b"]


def test_of_several_models_that_see_the_caller_names_one(ollama, reference):
    shown = ollama(**{"one__latest": ["vision"], "two__latest": ["vision"], "two__7b": ["vision"]})
    found, why = blueprint_vision._call_ollama_vlm_critic([reference])
    assert found is None and "one:latest, two:latest, two:7b" in why and not shown
    for asked, taken in (("two", "two:latest"), ("two:7b", "two:7b")):
        found, _ = blueprint_vision._call_ollama_vlm_critic([reference], critic_model=asked)
        assert found["criticModel"] == taken
    for asked in ("tw", "two:70b"):
        found, why = blueprint_vision._call_ollama_vlm_critic([reference], critic_model=asked)
        assert found is None and why == f"ollama_model_not_installed:{asked}"


def test_a_model_that_is_named_but_sees_no_pictures_is_not_shown_any(ollama, reference):
    shown = ollama(**{"writer__latest": ["completion"], "seer__latest": ["vision"]})
    found, why = blueprint_vision._call_ollama_vlm_critic([reference], critic_model="writer")
    assert found is None and why == "ollama_no_vision_model:writer:latest" and not shown


def test_meshy_builds_with_the_model_of_the_settings(store, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setenv("MESHY_API_KEY", "msy_test_key_0123456789")
    monkeypatch.setattr(providers, "_run_task", lambda key, payload, deadline: (asked.append(payload), (payload["mode"], {}))[1])
    monkeypatch.setattr(providers, "_download_glb", lambda task, output, deadline: None)
    providers.generate_meshy_glb(store, "a crate", output_path=tmp_path / "a.glb")
    ai_keys.configure_ai_provider(store, "meshy_api", model="meshy-7.1")
    providers.generate_meshy_glb(store, "a crate", output_path=tmp_path / "b.glb", refine=True)
    assert [(a["mode"], a.get("ai_model")) for a in asked] == [("preview", "latest"), ("preview", "meshy-7.1"), ("refine", None)]
