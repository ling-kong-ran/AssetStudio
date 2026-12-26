"""What the person set up is what is used: the tool of a picture server, a channel that is switched on.
Nothing else is taken because its name looks right or because it is the first one there."""
import json
import socket
import subprocess
import sys
import time

import pytest
from PIL import Image

from ai_stand_ins import local_only
from image_channel import one
from core_daemon.ai import channels, image_channels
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
def render_image(prompt: str, size: str = "1024x1024") -> str:
    return drawn("render_image", prompt=prompt)

@server.tool()
def sketch(about: str, after: list[str], prompt: int = 1, style: str = "ink", width: int = 64, height: int = 64) -> str:
    sizes = [list(Image.open(file).size) for file in after]
    return drawn("sketch", about=about, after=sizes, prompt=prompt, style=style, size=[width, height])

@server.tool()
def broken(prompt: str) -> str:
    raise ValueError("4K is not possible")

server.run(transport="streamable-http")
'''


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.fixture
def painter(store, tmp_path, monkeypatch):
    """A picture server with the tools `render_image`, which takes no references and explains itself, and `sketch`, whose `prompt` is a
    number. `painter(tool, **inputs)` chooses one in the settings and says what its inputs take; what it was asked for is in the file it
    returns."""
    local_only(monkeypatch)
    script, log = tmp_path / "server.py", tmp_path / "asked.json"
    script.write_text(SERVER)
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]

    def choose(tool, **inputs):
        channels.configure_ai_provider(store, "mcp_image", base_url=f"http://127.0.0.1:{port}/mcp", model=tool, enabled=True,
                                       tool_inputs=image_channels.ToolInputs(**inputs))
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
    log = painter("sketch", description="about", size=("width", "height"), form="path")
    assert Image.open(one(store, [reference]).path).size == (2048, 2048)
    assert json.loads(log.read_text()) == {
        "tool": "sketch", "about": "a crate", "after": [[64, 64]], "prompt": 1, "style": "ink", "size": [2048, 2048]}


def test_a_tool_whose_inputs_nobody_has_explained_is_not_tried(store, painter, reference):
    """It has an input called `prompt`, which is a number."""
    for inputs, left in (({}, "画面描述填到"), ({"description": "about"}, "尺寸填到"), ({"description": "about", "size": ()}, "参考图的传法")):
        log = painter("sketch", **inputs)
        with pytest.raises(Problem, match=f"「sketch」还没有选好「{left}」.*about, after, prompt, style, width, height"):
            one(store, [reference])
        assert not log.exists()


def test_a_tool_that_is_not_there_is_not_replaced_by_one_that_sounds_right(store, painter):
    log = painter("generate_image")
    with pytest.raises(Problem, match="没有叫「generate_image」的工具.*render_image, sketch, broken"):
        one(store)
    assert not log.exists()


def test_a_reference_is_not_dropped_when_the_tool_takes_none(store, painter, reference):
    log = painter("render_image")
    with pytest.raises(Problem, match="「render_image」不收参考图"):
        one(store, [reference])
    assert not log.exists()
    assert one(store).path.is_file()


def test_a_tool_that_refuses_is_heard_and_so_is_a_server_that_is_not_there(store, painter):
    painter("broken")
    with pytest.raises(Problem, match="生图 MCP 工具返回错误.*4K is not possible"):
        one(store)
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    channels.configure_ai_provider(store, "mcp_image", base_url=f"http://127.0.0.1:{port}/mcp")
    with pytest.raises(Problem, match="生图渠道出错（.+）"):
        one(store)


def test_a_channel_that_is_switched_off_draws_nothing(store):
    channels.configure_ai_provider(store, "own", enabled=False, api_key="sk-test", capability="image", protocol="openai_image", name="Own",
                                  base_url="https://own.example.invalid/v1", model="painter")
    assert channels.get_active_image_config(store) is None
    channels.configure_ai_provider(store, "own", enabled=True)
    assert channels.get_active_image_config(store)["id"] == "own"
