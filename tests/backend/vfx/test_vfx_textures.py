"""Pictures of an effect: from a file or an image provider into the archive, into a design and to the workshop."""
import asyncio
import base64
import contextlib
import hashlib
import json
import socket
import threading
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import vfx_textures
from core_daemon.const import const
from core_daemon.ai import channels, net
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.vfx import against, cutout, schema
from image_channel import artist
from vfx_designs import synthetic, textured

TOKEN = "vfx-texture-integration-test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


def encode(image, fmt="PNG"):
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def noise():
    return encode(Image.fromarray(np.random.default_rng(543).integers(0, 256, (512, 512, 4), dtype=np.uint8)))


@pytest.fixture
def provider(monkeypatch):
    """What the image channel was asked for."""
    calls = []
    artist(monkeypatch, lambda prompt, task: (calls.append(prompt), noise())[1])
    return calls


@pytest.fixture
def painted(monkeypatch):
    """What whoever draws was asked for, each with the pictures that went with it."""
    return artist(monkeypatch, lambda prompt, task: noise()).shown


def dropped(client, name, data):
    """A file as dropping it onto an input box hands it over."""
    return client.post("/production/agent-attachments", params={"name": name}, content=data).json()["attachment"]


def shows(data, colour):
    with Image.open(BytesIO(data)) as image:
        return any(max(abs(a - b) for a, b in zip(pixel, colour)) < 12 for _, pixel in image.convert("RGB").getcolors(1 << 24))


def using(texture, kind="surface", grid=(1, 1), **fields):
    """As much of a layer as says how its texture lies on it."""
    return dict(kind=kind, look=dict(mask=dict(type="image", texture=texture, grid=list(grid), cycles=0)), **fields)


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Store(tmp_path), TOKEN), headers=HEADERS) as made:
        yield made


def tool(store, **arguments):
    result = asyncio.run(create_compact_mcp(store).call_tool("vfx", arguments))
    return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_a_picture_becomes_a_grey_pattern_of_limited_size(fmt):
    source = Image.new("RGB", (2400, 1200), "black")
    source.paste((40, 90, 250), (800, 0, 1600, 1200))
    source.paste("white", (1600, 0, 2400, 1200))
    png, width, height = vfx_textures.process_texture_bytes(encode(source, fmt))
    with Image.open(BytesIO(png)) as image:
        assert image.mode == "LA" and image.size == (width, height) == (1024, 512)
        black, colour, white = (image.getpixel((x, 256))[0] for x in (170, 512, 850))
        assert black <= 3 < colour < white and white >= 250


def test_transparency_is_kept():
    source = Image.new("RGBA", (48, 16), (0, 0, 0, 255))
    source.paste((255, 255, 255, 88), (16, 0, 32, 16))
    png, *_ = vfx_textures.process_texture_bytes(encode(source))
    with Image.open(BytesIO(png)) as image:
        assert image.getchannel("A").tobytes() == source.getchannel("A").tobytes()


def test_corrupt_and_oversized_pictures_are_refused():
    png = encode(Image.new("RGB", (4, 4)))
    for invalid in (b"not an image", png[:-1], png[:-25], bytes(16 * 1024 * 1024 + 1)):
        with pytest.raises(Problem) as error:
            vfx_textures.process_texture_bytes(invalid)
        assert error.value.status == 422


def test_colour_is_a_choice_of_the_texture_entry_not_its_name_or_contents(client):
    sample = Image.new("RGBA", (12, 13), (42, 161, 95, 162))
    body = {"imageBase64": base64.b64encode(encode(sample)).decode(), "prompt": "black and white only"}
    outputs = []
    for rgba in [True, False]:
        made = client.post("/vfx/textures/import", json={**body, "rgba": rgba}).json()
        entry = vfx_textures.entry(made)
        assert entry.get("rgba", False) is rgba
        assert Image.open(BytesIO(base64.b64decode(entry["url"].split(",")[1]))).getpixel((0, 0)) == sample.getpixel((0, 0))
        outputs.append(entry)
    assert outputs[0]["textureId"] == outputs[1]["textureId"]
    graph = textured()["graph"]
    graph["textures"]["ramp"] = {**outputs[1], "rgba": "true"}
    assert any(p.path == "textures.ramp.rgba" for p in schema.problems(graph))
    assert client.post("/vfx/textures/import", json={**body, "rgba": 1}).status_code == 422
    assert client.post("/vfx/textures/generate", json={"prompt": "abc", "rgba": "false"}).status_code == 422
    assert "Alpha" in vfx_textures.texture_prompt("unchanged", [2, 2], ["solid"], rgba=True)


def test_import_answers_an_entry_a_design_takes_as_it_is(client):
    body = {"imageBase64": base64.b64encode(encode(Image.new("RGB", (80, 40), "white"), "JPEG")).decode(), "prompt": "a plain field"}
    assert client.post("/vfx/textures/import", json=body, headers={"Authorization": ""}).status_code == 401
    made = client.post("/vfx/textures/import", json=body).json()
    png = base64.b64decode(made["url"].split(",", 1)[1])
    assert made["textureId"] == hashlib.sha256(png).hexdigest()[:16] and (made["width"], made["height"]) == (80, 40)
    assert "path" not in made
    kept = client.get(f"/vfx/textures/{made['textureId']}")
    assert kept.content == png and kept.headers["content-type"] == "image/png"
    graph = textured()["graph"]
    graph["textures"]["ramp"] = vfx_textures.entry(made)
    assert schema.validate(graph)
    assert client.get("/vfx/textures/0000000000000000").status_code == 404
    assert client.post("/vfx/textures/import", json={**body, "prompt": " "}).status_code == 422
    assert client.post("/vfx/textures/import", json={**body, "layerId": "x"}).status_code == 422


def test_the_words_reach_the_provider_unchanged(client, provider):
    for prompt in ("哥特血纹法阵", "没有闪电的圆环", "a hexagon, twice"):
        assert client.post("/vfx/textures/generate", json={"prompt": prompt}).json()["source"] == "mine"
        assert prompt in provider[-1]
    client.post("/vfx/textures/generate", json={"prompt": "smoke", "name": "puffs", "layers": [using("puffs", grid=[4, 2])]})
    assert "4 columns and 2 rows" in provider[-1] and len(provider) == 4


LIES = {"card": using("one"), "streak": using("one", "particles", draw=dict(type="streak")), "ribbon": using("one", "ribbon"),
        "solid": using("one", "mesh", shape=dict(type="revolve")), "body": using("one", "mesh", shape=dict(type="body"))}


@pytest.mark.parametrize("on, layer", LIES.items())
def test_whoever_draws_knows_what_the_picture_is_laid_on(client, provider, on, layer):
    """The kind of the layer says it, and nothing in the words or the name does."""
    for name, words in (("one", "a wrapped ribbon"), ("ribbon_streak", "a leaf")):
        used = {**layer, "look": using(name)["look"]}
        assert vfx_textures.asked_of([used, using("another", "ribbon")], name) == ([1, 1], [on])
        assert client.post("/vfx/textures/generate", json={"prompt": words, "name": name, "layers": [used]}).status_code == 200
        assert vfx_textures.LAID[on] in provider[-1] and not any(text in provider[-1] for key, text in vfx_textures.LAID.items() if key != on)


def test_one_texture_can_be_laid_in_several_ways_but_has_one_layout_of_frames(client, provider):
    for layers in ([using("one"), using("one", grid=(2, 2))], [using("another")]):
        told = client.post("/vfx/textures/generate", json={"prompt": "a leaf", "name": "one", "layers": layers})
        assert told.status_code == 422 and "one" in told.json()["detail"]
    assert not provider
    assert vfx_textures.asked_of([using("one"), using("one", "particles", draw=dict(type="sprite"))], "one")[1] == ["card"]
    assert client.post("/vfx/textures/generate", json={"prompt": "a leaf", "name": "one", "layers": list(LIES.values())[1:3]}).status_code == 200
    assert vfx_textures.LAID["streak"] in provider[-1] and vfx_textures.LAID["ribbon"] in provider[-1] and vfx_textures.LAID["card"] not in provider[-1]


def test_nobody_but_the_design_decides_how_many_shapes_there_are_and_where(client, provider):
    """What the app says by itself are facts about the square, not a wish for one shape, its place, its size or an empty margin."""
    client.post("/vfx/textures/generate", json={"prompt": "BRIEF"})
    own = vfx_textures.texture_prompt("", [1, 1], list(vfx_textures.LAID)).lower()
    assert "BRIEF" in provider[-1] and not [word for word in ("centred", "one shape", "margin", "stay clear", "stays clear", "no text", "no frame") if word in own]


def test_an_agent_says_what_its_texture_is_laid_on(tmp_path, provider):
    store = Store(tmp_path)
    assert tool(store, action="generate_texture", prompt="a leaf", params={"on": ["ribbon"]})["ok"] and vfx_textures.LAID["ribbon"] in provider[-1]
    told = tool(store, action="generate_texture", prompt="a leaf", params={"on": ["water"]})
    assert not tool(store, action="generate_texture", prompt="a leaf", params={"on": "ribbon"})["ok"]
    assert not told["ok"] and all(on in json.dumps(told, ensure_ascii=False) for on in vfx_textures.LAID) and len(provider) == 1


def test_a_picture_that_goes_around_a_body_has_no_step_where_it_meets_itself(tmp_path, monkeypatch):
    ramp = np.repeat(np.linspace(0, 255, 256)[None], 64, 0).astype("u1")
    artist(monkeypatch, lambda prompt, task: encode(Image.fromarray(ramp)))
    step = {}
    for on in ("solid", "ribbon"):
        made = vfx_textures.generate_vfx_texture(Store(tmp_path), prompt="a ramp", on=[on])
        with Image.open(made["path"]) as image:
            row = np.asarray(image.convert("RGB"), float)[32, :, 0]
        step[on] = abs(row[0] - row[-1])
        assert (made["width"], made["height"]) == image.size
    assert step["solid"] < 4 and step["ribbon"] > 240


def test_a_person_orders_a_texture_with_pictures_and_with_the_one_it_replaces(client, painted):
    red, blue = (Image.new("RGB", (40, 30), colour) for colour in ("red", "blue"))
    one, two = dropped(client, "one.png", encode(red)), dropped(client, "two.png", encode(blue))
    order = lambda **more: client.post("/vfx/textures/generate", json={"prompt": "a leaf", **more})
    assert order(attachments=[one]).status_code == 200
    words, (given,) = painted[-1]
    assert shows(given, (255, 0, 0)) and f"Picture 1 is {vfx_textures.GIVEN}." in words
    # Half transparent: whoever draws sees it as dark as the effect shows it.
    pattern = Image.new("RGBA", (20, 20), (255, 255, 255, 128))
    assert order(attachments=[one, two], soFar=vfx_textures.data_url(encode(pattern))).status_code == 200
    words, (first, second, last) = painted[-1]
    assert shows(first, (255, 0, 0)) and not shows(first, (0, 0, 255)) and shows(second, (0, 0, 255)) and shows(last, (128, 128, 128))
    assert all(f"Picture {n} is {what}." in words for n, what in enumerate((vfx_textures.GIVEN, vfx_textures.GIVEN, vfx_textures.SO_FAR), 1))
    assert order().status_code == 200 and painted[-1][1] == [] and "Picture" not in painted[-1][0]
    told = order(attachments=[dropped(client, "notes.txt", b"words")])
    assert told.status_code == 422 and "notes.txt" in told.json()["detail"] and len(painted) == 3
    assert order(soFar="data:image/png;base64,AAAA").status_code == 422 and len(painted) == 3


def test_an_agent_orders_a_texture_with_pictures_a_video_and_the_one_it_replaces(tmp_path, painted):
    from test_workflow_vfx_graph import film

    store, still, video, last = Store(tmp_path / "studio"), tmp_path / "still.png", tmp_path / "clip.mp4", tmp_path / "last.png"
    still.write_bytes(encode(Image.new("RGB", (40, 30), "red")))
    last.write_bytes(encode(Image.new("RGB", (16, 16), (90, 90, 90))))
    film(video, [40] * 15 + [200] * 15)
    order = lambda *pictures: tool(store, action="generate_texture", prompt="a leaf", params={"pictures": list(pictures)})
    assert order({"image_path": str(still), "shows": "reference"}, {"video_path": str(video), "shows": "reference"}, {"image_path": str(last), "shows": "current"})["ok"]
    words, (red, *moments, so_far) = painted[0]
    assert shows(red, (255, 0, 0)) and shows(moments[0], (40,) * 3) and shows(moments[-1], (200,) * 3) and shows(so_far, (90,) * 3)
    kinds = [vfx_textures.GIVEN, *[vfx_textures.MOMENTS] * len(moments), vfx_textures.SO_FAR]
    assert len(moments) == 2 and all(f"Picture {n} is {what}." in words for n, what in enumerate(kinds, 1))
    current = {"image_path": str(last), "shows": "current"}
    for wrong in ([current, current], [{"video_path": str(video), "shows": "current"}], [{**current, "shows": "wish"}], [{**current, "seconds": 1}],
                  [{"image_path": str(tmp_path / "gone.png"), "shows": "reference"}]):
        assert not order(*wrong)["ok"], wrong
    assert len(painted) == 1


@pytest.mark.parametrize("answers", [False, True])
def test_a_channel_that_cannot_be_reached_is_named_with_the_reason(tmp_path, monkeypatch, answers):
    """Nobody listens at its address, or the connection is closed without an answer."""
    monkeypatch.setattr(net, "SHORT_PAUSES", (0, 0))
    with socket.create_server(("127.0.0.1", 0)) as server, TestClient(create_app(Store(tmp_path), TOKEN), headers=HEADERS) as client:
        channels.configure_ai_provider(client.app.state.store, "openai_image", base_url=f"http://127.0.0.1:{server.getsockname()[1]}/v1",
                                      model="painter", api_key="sk-test-0123456789", enabled=True)
        if answers:
            def close():
                with contextlib.suppress(OSError):  # the end of the test closes the server
                    while True:
                        with server.accept()[0] as line:
                            line.recv(65536)

            threading.Thread(target=close, daemon=True).start()
        else:
            server.close()
        told = client.post("/vfx/textures/generate", json={"prompt": "a spark"})
    assert told.status_code == 503 and told.json()["detail"].startswith("生图渠道出错（") and len(told.json()["detail"]) > 12


def test_a_failed_provider_is_an_error_and_never_a_stand_in(tmp_path, monkeypatch):
    def fail(prompt, task):
        raise Problem(503, "provider unavailable")

    settings = artist(monkeypatch, fail)
    with pytest.raises(Problem, match="provider unavailable"):
        vfx_textures.generate_vfx_texture(Store(tmp_path), prompt="material")
    settings.chosen = None
    with pytest.raises(Problem, match="生图渠道") as nobody:
        vfx_textures.generate_vfx_texture(Store(tmp_path), prompt="material")
    assert nobody.value.code == "IMAGE_GEN_NOT_CONFIGURED"


def test_a_picture_smaller_than_asked_for_is_only_mentioned_when_the_pattern_is_smaller_too(tmp_path, monkeypatch):
    store, sides = Store(tmp_path), [64, const("size.effect_texture")]
    artist(monkeypatch, lambda prompt, task: encode(Image.new("RGB", (sides.pop(0),) * 2, "white")), warning="it came out smaller")
    made = [vfx_textures.generate_vfx_texture(store, prompt=prompt) for prompt in ("a leaf", "a leaf")]
    assert [(one["width"], one.get("warning")) for one in made] == [(64, "it came out smaller"), (const("size.effect_texture"), None)]


def test_agents_name_pictures_and_the_server_fills_them_in(tmp_path):
    store = Store(tmp_path)
    source = tmp_path / "noise.png"
    source.write_bytes(noise())
    made = tool(store, action="set_texture", prompt="grain", params={"image_path": str(source)})
    entry = made["data"]["entry"]
    assert made["ok"] and set(entry) == {"textureId", "prompt"} and "base64" not in json.dumps(made)

    item = textured()
    item["graph"]["textures"]["ramp"] = entry
    found = tool(store, action="check", params={"graph": item["graph"]})["data"]
    assert found["ok"] and found["texturesToDraw"] == {}
    item["graph"]["textures"]["ramp"] = {"prompt": "still to be drawn"}
    assert tool(store, action="check", params={"graph": item["graph"]})["data"]["texturesToDraw"] == {"ramp": "still to be drawn"}
    refused = tool(store, action="add_to_scene", params={"spec": item, "waitSeconds": 0})
    assert not refused["ok"] and "ramp" in json.dumps(refused)
    item["graph"]["textures"]["ramp"] = {"textureId": "0" * 16, "prompt": "x"}
    assert not tool(store, action="add_to_scene", params={"spec": item, "waitSeconds": 0})["ok"]
    assert store.claim("app") is None

    item["graph"]["textures"]["ramp"] = entry
    assert tool(store, action="add_to_scene", params={"spec": item, "waitSeconds": 0})["ok"]
    command = store.claim("app")["command"]
    assert command["type"] == "vfx.create" and command["graph"]["textures"]["ramp"]["url"].startswith("data:image/png;base64,")
    assert schema.validate(command["graph"])


@pytest.mark.parametrize("action", ["set_texture", "generate_texture"])
def test_a_picture_goes_into_a_placed_effect_by_its_name(tmp_path, provider, action):
    store = Store(tmp_path)
    source = tmp_path / "noise.png"
    source.write_bytes(noise())
    params = {"waitSeconds": 0, **({"image_path": str(source)} if action == "set_texture" else {})}
    assert not tool(store, action=action, prompt="grain", item_id="effect-7", params=params)["ok"]
    out = tool(store, action=action, prompt="grain", item_id="effect-7", texture="ramp", params=params)
    assert out["ok"] and out["data"]["job"]["status"] == "queued"
    command = store.claim("app")["command"]
    assert {k: command[k] for k in ("type", "id", "name", "target")} == {"type": "vfx.texture", "id": "effect-7", "name": "ramp", "target": "vfx"}
    assert set(command["texture"]) == set(vfx_textures.ENTRY_FIELDS)


def test_agents_change_a_placed_effect_with_a_checked_design(tmp_path):
    store = Store(tmp_path)
    graph = synthetic("shield")["graph"]
    assert tool(store, action="update_item", item_id="a", params={"waitSeconds": 0, "patch": {"vfx": graph, "scale": 2}})["ok"]
    assert store.claim("app")["command"]["patch"] == {"vfx": graph, "scale": 2}
    graph["layers"][0]["kind"] = "sparkle"
    for params in ({"patch": {"vfx": graph}}, {"scale": 2}, {"patch": {}}):
        assert not tool(store, action="update_item", item_id="a", params={"waitSeconds": 0, **params})["ok"]
    assert store.claim("app") is None


# ------------------------------------------------------------------------------------------------ the place of a reference

VIEW = {"part": [0, 0, 1, 1], "down": 35.0, "width": 8.0, "aim": 0.4, "quiet": None}
SIZE = (1280, 720)


def ground(view, size, *, tiles=1.0):
    """A chessboard on the ground, 6 by 4 metres around the middle, as the camera of the comparison sees it."""
    _, camera = against.as_filmed(view, Image.new("L", size), size[0])
    eye, target = np.array(camera["eye"]), np.array(camera["target"])
    ahead = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(ahead, (0, 1, 0)) / np.linalg.norm(np.cross(ahead, (0, 1, 0)))
    x, y = np.meshgrid((np.arange(size[0]) + 0.5) / size[1] * 2 - size[0] / size[1], 1 - (np.arange(size[1]) + 0.5) / size[1] * 2)
    slope = np.tan(np.radians(against.stage.FOV / 2))
    ray = ahead + slope * (x[..., None] * right + y[..., None] * np.cross(right, ahead))
    there = eye - ray * (eye[1] / np.where(ray[..., 1] < 0, ray[..., 1], np.nan))[..., None]
    white = (np.floor(there[..., 0] / tiles) + np.floor(there[..., 2] / tiles)) % 2 == 0
    inside = (np.abs(there[..., 0]) < 3) & (np.abs(there[..., 2]) < 2)
    return Image.fromarray(np.where(inside, np.where(white, 255, 90), 0).astype("u1")).convert("RGB")


def references(tmp_path, *stills, films=1, view=None):
    paths = {}
    for number, picture in stills:
        picture.save(tmp_path / f"{number}.png")
        paths[number] = str(tmp_path / f"{number}.png")
    Image.new("RGB", SIZE).save(tmp_path / "moment.png")
    return cutout.References(paths, [against.Film("clip.mp4", [(0.0, str(tmp_path / "moment.png")), (2.0, str(tmp_path / "moment.png"))])] * films, view)


def place(**changes):
    return {"seconds": 1.0, "across": [-0.3, 0.3], "up": [-0.2, 0.05], "flat": False, **changes}


@pytest.mark.parametrize("view, up", [(VIEW, [-0.28, 0.12]), ({**VIEW, "down": 20.0, "width": 14.0, "aim": 1.5}, [-0.28, 0.12]), ({**VIEW, "down": 90.0, "aim": 0.0}, [-0.28, 0.28])])
def test_what_lies_on_the_ground_is_straightened_to_how_it_looks_from_above(monkeypatch, tmp_path, view, up):
    monkeypatch.setattr(cutout.film, "at", lambda path, seconds, part: ground(view, SIZE))
    shown, where = references(tmp_path, view=view), place(across=[-0.5, 0.5], up=up, flat=True)
    assert not cutout.problems({"a": {"prompt": "x", "reference": where}}, shown)
    seen = np.asarray(cutout.cut(where, shown).convert("L")).astype(int)
    # The board is 6 metres wide and 4 deep: every tile is a square of one size, wherever it lay in the picture.
    board = seen > 45
    rows, columns = np.flatnonzero(board.any(1)), np.flatnonzero(board.any(0))
    deep, wide = rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1
    tile = wide / 6
    assert deep / tile == pytest.approx(4, abs=0.12)
    centres = [[seen[int(rows[0] + (z + 0.5) * tile), int(columns[0] + (x + 0.5) * tile)] for x in range(6)] for z in range(4)]
    assert [[value > 170 for value in row] for row in centres] == [[(x - 3 + z - 2) % 2 == 0 for x in range(6)] for z in range(4)]


def test_a_place_that_does_not_lie_flat_is_cut_out_as_it_is_and_another_place_is_another_picture(tmp_path):
    picture = Image.new("RGB", (400, 200), "black")
    picture.paste("red", (0, 0, 200, 100))
    picture.paste("blue", (200, 100, 400, 200))
    shown = references(tmp_path, (3, picture))
    cut = lambda across, up: cutout.cut({"picture": 3, "across": across, "up": up, "flat": False}, shown)
    left, right = cut([-0.5, 0], [0, 0.25]), cut([0, 0.5], [-0.25, 0])
    assert left.size == right.size == (200, 100)
    assert left.getcolors() == [(20000, (255, 0, 0))] and right.getcolors() == [(20000, (0, 0, 255))]


def test_a_place_that_is_not_there_is_named_with_what_there_is(tmp_path):
    still = Image.new("RGB", (400, 200))
    all_, video = references(tmp_path, (2, still), (5, still), view=VIEW), references(tmp_path)
    assert not cutout.problems({"a": {"prompt": "x", "reference": place(flat=True)}, "b": {"prompt": "x"}}, all_)
    for shown, where, at, words in (
        (None, place(), "", "去掉 reference"),
        (cutout.References(), place(), "", "去掉 reference"),
        (all_, place(seconds=None, picture=3), ".picture", "2, 5"),
        (video, place(seconds=None, picture=1), ".picture", "写 seconds"),
        (all_, place(seconds=2.5), ".seconds", "0 到 2 "),
        (references(tmp_path, (2, still), films=0), place(), ".seconds", "写 picture，可用的参考图片是 2"),
        (references(tmp_path, films=2), place(), ".seconds", "2 段"),
        (all_, place(up=[-0.3, 0]), ".up", "-0.281 到 0.281"),
        (all_, place(seconds=None, picture=2, up=[0, 0.26]), ".up", "-0.25 到 0.25"),
        (all_, place(seconds=None, picture=2, flat=True), ".flat", "写 false"),
        (video, place(flat=True), ".flat", "写 false"),
        (references(tmp_path, view={**VIEW, "down": 10.0}), place(up=[-0.2, 0.2], flat=True), ".up", "最高 0.108"),
        (references(tmp_path, view={**VIEW, "down": -20.0, "aim": 0.0}), place(flat=True), ".flat", "写 false"),
        (references(tmp_path, view={**VIEW, "down": -18.0, "aim": 9.0}), place(up=[-0.28, -0.2], flat=True), ".flat", "写 false"),
    ):
        (found,) = cutout.problems({"a": {"prompt": "x", "reference": where}}, shown)
        assert found.path == f"textures.a.reference{at}" and words in found.message, (where, str(found))


def test_a_place_that_does_not_fit_the_format_is_a_problem_of_the_design(subtests):
    for where, at in [
        (place(picture=1), ""), (place(seconds=None), ""), (place(seconds=-1), ".seconds"), (place(seconds=None, picture=0), ".picture"), (place(across=[-0.6, 0]), ".across[0]"),
        (place(across=[0.2, 0.2]), ".across"), (place(up=[0.1, -0.1]), ".up"), (place(flat="yes"), ".flat"), (place(where="left"), ""),
        ({key: value for key, value in place().items() if key != "flat"}, ""), ("the left", ""),
    ]:
        with subtests.test(where=where):
            graph = textured()["graph"]
            graph["textures"]["ramp"]["reference"] = where
            assert [one.path for one in schema.problems(graph)] == ["textures.ramp.reference" + at]
            graph["textures"]["ramp"]["reference"] = place()
            assert schema.validate(graph)


def test_a_design_that_names_a_place_is_refused_where_nobody_has_the_reference(tmp_path, painted):
    store, item = Store(tmp_path), textured()
    item["graph"]["textures"]["ramp"] = {"prompt": "a leaf", "reference": place()}
    found = tool(store, action="check", params={"graph": item["graph"]})["data"]
    assert not found["ok"] and [one["path"] for one in found["problems"]] == ["textures.ramp.reference"] and found["texturesToDraw"] == {}
    item["graph"]["textures"]["ramp"].pop("reference")
    assert tool(store, action="check", params={"graph": item["graph"]})["data"]["ok"]
    assert not painted
