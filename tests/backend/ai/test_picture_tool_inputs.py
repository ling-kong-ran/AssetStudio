"""What the person says in the settings about the inputs of the picture tool of an MCP server: kept with the channel, for this tool only,
and tried by the test button the way a picture would find it."""
import pytest
from fastapi.testclient import TestClient

import ai_engines as engines
from ai_engines import store  # noqa: F401
from ai_stand_ins import only_this_computer, place  # noqa: F401
from core_daemon.ai import channels
from core_daemon.api import create_app
from core_daemon.store import Problem
from image_channel import one

TEXT = {"type": "string"}
# Its inputs are called something else than they are: `prompt` is a number, `image` the kind of file it makes, `title` a text like `scene`.
ODD = {"name": "odd", "inputSchema": {"type": "object", "required": ["scene"], "properties": {
    "prompt": {"type": "integer"}, "image": {"type": "string", "enum": ["png", "jpeg"]}, "title": TEXT, "scene": TEXT,
    "after": {"type": "array", "items": TEXT}}}}
PLAIN = {"name": "plain", "inputSchema": {"type": "object", "properties": {"words": TEXT, "canvas": {"type": "string", "enum": ["2048x2048"]}}}}
SAID = {"description": "scene", "size": [], "references": "after", "form": "path"}
NOTHING = {"description": None, "size": None, "references": None, "form": None}


@pytest.fixture
def client(store):
    with TestClient(create_app(store, "tok"), client=("127.0.0.1", 5000)) as asking:
        asking.headers["Authorization"] = "Bearer tok"
        yield asking


@pytest.fixture
def own(client, place):
    """`own(**fields)` saves the channel with the tool `odd` and gives it as it is listed, or the answer that refuses it."""
    place.tools = [ODD, PLAIN]

    def saved(**fields):
        answer = client.post("/production/ai/keys", json={"providerId": "own", **fields})
        return next(p for p in answer.json()["providers"] if p["id"] == "own") if answer.status_code == 200 else answer

    saved(name="Own", capability="image", protocol="mcp_image", baseUrl=place.at("own", "/mcp"), model="odd")
    return saved


def test_they_are_kept_with_the_channel_for_the_tool_they_belong_to(own):
    assert own()["toolInputs"] == NOTHING
    assert own(toolInputs=SAID)["toolInputs"] == SAID
    assert own(imageSize="1024x1024", model="odd", name="Mine")["toolInputs"] == SAID, "nothing about the tool has changed"
    assert own(toolInputs={"description": "title"})["toolInputs"] == {**NOTHING, "description": "title"}, "what is left out is not said"
    own(toolInputs=SAID)
    assert own(model="plain")["toolInputs"] == NOTHING
    assert own(model="odd")["toolInputs"] == NOTHING
    assert own(model="plain", toolInputs={"description": "words"})["toolInputs"]["description"] == "words"
    assert own(protocol="openai_image")["toolInputs"] == NOTHING
    assert own(protocol="mcp_image")["toolInputs"] == NOTHING


@pytest.mark.parametrize("fields, words", [
    ({"toolInputs": {"prompt": "scene"}}, "prompt"),  # there is one name for each
    ({"toolInputs": {"form": "url"}}, "form"),
    ({"toolInputs": {"description": ""}}, "description"),
    ({"toolInputs": {"size": ["a", "b", "c"]}}, "size"),
    ({"toolInputs": {"size": ["a", ""]}}, "宽度和高度"),
    ({"toolInputs": SAID, "protocol": "openai_image"}, "openai_image"),
])
def test_what_makes_no_sense_is_not_saved(own, fields, words):
    own(toolInputs=SAID)
    refused = own(**fields)
    assert refused.status_code == 422 and words in refused.text
    assert (own()["protocol"], own()["toolInputs"]) == ("mcp_image", SAID)


def test_the_list_of_tools_comes_with_what_their_inputs_take(client, own):
    """Without a key, which such a server need not have."""
    listed = client.post("/production/ai/keys/models", json={"providerId": "own"}).json()
    assert listed["ok"] and listed["models"] == ["odd", "plain"]
    assert listed["tools"] == [
        {"name": "odd", "settled": NOTHING, "descriptions": ["title", "scene"], "sizes": ["title", "scene"], "numbers": ["prompt"],
         "references": ["title", "scene", "after"], "forms": {}},
        {"name": "plain", "settled": {**NOTHING, "description": "words", "size": ["canvas"]}, "descriptions": ["words"], "sizes": ["canvas"],
         "numbers": [], "references": [], "forms": {}}]


def test_the_test_button_finds_what_a_picture_would_find(client, own, store, place, tmp_path):
    def tried(**fields):
        return client.post("/production/ai/keys/test", json={"providerId": "own", **fields}).json()

    with pytest.raises(Problem, match="「画面描述填到」") as failed:
        one(store)
    found = tried()
    assert found["ok"] is False and found["message"] == str(failed.value) and [tool["name"] for tool in found["tools"]] == ["odd", "plain"]
    # What is in the form and not saved yet is what is tried, also for a channel that does not exist yet.
    assert "「尺寸填到」" in tried(toolInputs={"description": "scene"})["message"]
    whole = tried(toolInputs=SAID)
    assert whole["ok"] and "warnings" not in whole
    new = {"providerId": None, "protocol": "mcp_image", "baseUrl": place.at("own", "/mcp")}
    assert tried(**new, model="odd", toolInputs=SAID)["ok"] and not tried(**new, model="odd")["ok"]
    assert "没有叫「other」的工具" in tried(model="other")["message"]
    # It draws, and not after a picture.
    some = tried(toolInputs={**SAID, "form": None})
    assert some["ok"] and "「参考图的传法」" in some["warnings"][0]
    plain = tried(model="plain")
    assert plain["ok"] and "不收参考图" in plain["warnings"][0], "the saved inputs are those of another tool"
    assert not place.of("picture"), "a test draws nothing"
    own(toolInputs=SAID)
    assert tried()["ok"]


def test_a_picture_is_drawn_with_what_was_saved(own, store, place, tmp_path):
    from ai_stand_ins import png

    own(toolInputs=SAID)
    (tmp_path / "given.png").write_bytes(png())
    one(store, [tmp_path / "given.png"])
    (call,) = place.of("picture")
    given = call.body["params"]["arguments"]
    assert set(given) == {"scene", "after"} and given["scene"] == "a crate" and len(given["after"]) == 1


def test_another_channel_is_listed_and_tested_as_before(client, store, place):
    engines.channel(store, "talks", place.at("talks", "/v1"))
    for path in ("models", "test"):
        found = client.post(f"/production/ai/keys/{path}", json={"providerId": "talks"}).json()
        assert found["ok"] and found["models"] == ["model-a"] and not {"tools", "warnings"} & found.keys()
    assert client.post("/production/ai/keys/test", json={"providerId": "nobody"}).status_code == 404
    channels.configure_ai_provider(store, "talks", clear_key=True)
    refused = client.post("/production/ai/keys/models", json={"providerId": "talks"})
    assert refused.status_code == 422 and "API Key" in refused.text
