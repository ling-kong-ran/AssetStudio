"""A dialogue model behind an API key that refuses more than one picture with a request (ai/chat.py `_Album`)."""
import base64
import json

import httpx
import pytest

from ai_stand_ins import in_place_of_the_network, png
from core_daemon.ai import Outside, answer, channels, chat
from core_daemon.store import Problem, Store

FILES = {"concept.png": png(40), "side.png": png(41), "back.png": png(42)}
ASKED = "How many legs does it have?"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "_SINGLE", set())
    store = Store(tmp_path / "library")
    channels.configure_ai_provider(store, "own", name="own", protocol="openai", capability="dialogue", base_url="https://own.example.invalid",
                                   model="small", api_key="sk-test", enabled=True, set_active=True)
    return store


@pytest.fixture
def small(monkeypatch):
    """`small(says)`: a service that takes `most` pictures; `says(text, picture)` is its answer, a text or a call of a tool. Gives (text, names of the
    pictures) of all requests."""
    names, asked = {base64.b64encode(data).decode(): name for name, data in FILES.items()}, []

    def use(says, most=1):
        def handle(request):
            content = json.loads(request.content)["messages"][-1]["content"]
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
            text = "\n".join(part["text"] for part in parts if part["type"] == "text")
            shown = [names[part["image_url"]["url"].partition("base64,")[2]] for part in parts if part["type"] == "image_url"]
            asked.append((text, shown))
            if len(shown) > most:
                return httpx.Response(400, json={"error": {"message": "at most 1 image"}})
            said = says(text, shown)
            message = {"content": said} if isinstance(said, str) else {"content": None, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": said[0], "arguments": json.dumps(said[1])}}]}
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop" if isinstance(said, str) else "tool_calls", "message": message}]})

        in_place_of_the_network(monkeypatch, handle)
        return asked

    return use


def noted(text, shown):
    return f"I see {shown[0]}" if "Do not answer the request yet" in text else '{"n": 4}'


def test_it_is_shown_every_picture_by_itself_and_answers_from_its_notes(store, small):
    asked, lines = small(noted), []
    given = answer.ask(Outside(store, say=lines.append), ASKED, lambda data: data["n"], files=FILES).value
    assert given == 4
    assert [shown for _, shown in asked] == [list(FILES), ["concept.png"], ["side.png"], ["back.png"], []]
    assert all(ASKED in text for text, _ in asked)
    assert "I see concept.png" in asked[2][0] and "I see back.png" not in asked[2][0], "it can compare with what it wrote down before"
    assert all(f"I see {name}" in asked[4][0] for name in FILES)
    assert "small" in lines[0]["text"] and "3 张图" in lines[0]["text"], "the person hears why it takes longer"


def test_it_may_have_a_picture_back_while_it_answers(store, small):
    turns = iter(['```json\n{"look_at": 2}\n```', '{"n": 4}'])
    asked = small(lambda text, shown: noted(text, shown) if "Do not answer" in text else next(turns))
    assert answer.ask(Outside(store), ASKED, lambda data: data["n"], files=FILES).value == 4
    assert asked[-1][1] == ["side.png"]


def test_a_model_that_always_wants_to_look_again_comes_to_an_end(store, small):
    asked = small(lambda text, shown: noted(text, shown) if "Do not answer" in text else '{"look_at": 1}' if "look_at" in text else '{"n": 4}')
    assert answer.ask(Outside(store), ASKED, lambda data: data["n"], files=FILES).value == 4
    assert len(asked) == 1 + 3 + 3 + 1


def test_a_correction_does_not_look_at_them_all_again_and_the_next_question_does_not_try_all_at_once(store, small):
    numbers = iter([3, 4, 4])
    asked = small(lambda text, shown: noted(text, shown) if "Do not answer" in text else json.dumps({"n": next(numbers)}))

    def four(data):
        if data["n"] != 4:
            raise ValueError("count again")
        return data["n"]

    assert answer.ask(Outside(store), ASKED, four, files=FILES).value == 4
    assert [len(shown) for _, shown in asked] == [3, 1, 1, 1, 0, 0] and "count again" in asked[-1][0]
    del asked[:]
    assert answer.ask(Outside(store), ASKED, four, files=FILES).value == 4
    assert [len(shown) for _, shown in asked] == [1, 1, 1, 0]


@pytest.mark.parametrize("most, files", [(0, FILES), (0, {"concept.png": FILES["concept.png"]})])
def test_a_model_that_takes_no_picture_is_an_error_as_before(store, small, most, files):
    asked = small(noted, most)
    with pytest.raises(Problem) as refused:
        answer.ask(Outside(store), ASKED, lambda data: data["n"], files=files)
    assert refused.value.code == "LLM_REQUEST_REFUSED" and not chat._SINGLE
    assert len(asked) == min(2, len(files))


def test_a_model_that_takes_them_all_gets_them_all_at_once(store, small):
    asked = small(noted, 3)
    assert answer.ask(Outside(store), ASKED, lambda data: data["n"], files=FILES).value == 4
    assert [shown for _, shown in asked] == [list(FILES)]


def test_in_a_conversation_it_can_look_again_with_a_tool(store, small):
    done = []
    turns = iter([("look_at_picture", {"number": 9, "question": "legs?"}), ("look_at_picture", {"number": 3, "question": "How many legs?"}),
                  ("carve", {}), "Done."])

    def says(text, shown):
        if "Do not answer" in text:
            return noted(text, shown)
        return "Four legs." if shown else next(turns)

    asked = small(says)
    carve = chat.Tool("carve", "Carves.", {"type": "object"}, lambda given: done.append(given) or {"ok": True})
    said = chat.converse(Outside(store), "You help.", [chat.Message("user", ASKED, tuple(FILES.values()))], [carve])
    assert said.text == "Done." and done == [{}]
    assert [(row["tool"], row["ok"]) for row in said.tools] == [("look_at_picture", False), ("look_at_picture", True), ("carve", True)]
    assert [shown for _, shown in asked if shown] == [list(FILES), ["concept.png"], ["side.png"], ["back.png"], ["back.png"]]
    assert "How many legs?" in next(text for text, shown in reversed(asked) if shown)
