"""A provider may answer with the address of the picture instead of the picture. The same call tries the download a few times.
After that the picture has failed like any other: the reason is told, and a retry has a new one drawn.

Nothing leaves this computer: an HTTP client that never connects stands in for the network.
"""
import io
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from core_daemon import ai_keys, concept_drafts, concept_guide, live_turns, media, turnaround_draw
from core_daemon.ai import channels, net
from core_daemon.store import Problem, Store


def picture():
    out = io.BytesIO()
    Image.new("RGB", (2048, 2048), "#5080a0").save(out, "PNG")
    return out.getvalue()


DRAWN = picture()
AWAY = [httpx.ConnectError("no route"), httpx.ConnectTimeout("slow"), httpx.ReadTimeout("slow"), 503]


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.fixture
def network(store, monkeypatch):
    """`drawn`: the pictures asked for. `host`: what the host of the pictures does, an exception, a status or None for the picture."""
    seen = SimpleNamespace(drawn=[], fetched=[], host=None)
    real = httpx.Client

    def handle(request):
        if request.method == "POST":
            seen.drawn.append(str(request.url))
            return httpx.Response(200, json={"data": [{"url": f"https://pictures.example.invalid/{len(seen.drawn)}.png"}]})
        seen.fetched.append(str(request.url))
        host = seen.host.pop(0) if isinstance(seen.host, list) else seen.host
        if isinstance(host, BaseException):
            raise host
        return httpx.Response(host or 200, content=b"" if host else DRAWN)

    monkeypatch.setattr(httpx, "Client", lambda **options: real(transport=httpx.MockTransport(handle), **options))
    monkeypatch.setattr(net, "FETCH_PAUSES", (0, 0))
    channel(store)
    return seen


def channel(store, name="own"):
    channels.configure_ai_provider(store, name, enabled=True, api_key="sk-test", capability="image", protocol="openai_image", name=name,
                                  base_url=f"https://{name}.example.invalid/v1", model="painter")


@pytest.fixture
def concept(tmp_path):
    path = tmp_path / "concept.png"
    Image.new("RGB", (600, 600), "white").save(path)
    return path


@pytest.fixture(params=["a step", "a step with a reference", "a workshop", "four views", "a concept draft", "a single picture"])
def ask(request, store, concept, tmp_path, monkeypatch):
    """Every way a picture is asked for, as a function that asks for the same one each time."""
    monkeypatch.setattr(concept_guide, "check", lambda *a, **k: {"ok": True, "findings": [], "vision": {"used": True}})
    monkeypatch.setattr(live_turns, "get", lambda *_: {"status": "running", "scope": "vfx", "retryCount": 0})
    monkeypatch.setattr(live_turns, "append_event", lambda *_: None)

    def views():
        sheet = tmp_path / "sheet.png"
        turnaround_draw.draw(store, concept, "four views", sheet, task="job")
        return sheet.read_bytes()

    def draft():
        """The agent proposes one, and the person has it tried again."""
        known = concept_drafts.list_drafts(store)
        made = concept_drafts.another(store, known[0]["id"]) if known else concept_drafts.propose(store, description="a crate", count=1)
        return concept_drafts.candidate_image_path(store, made["id"], made["candidates"][-1]["id"])[0].read_bytes()

    def step(*refs):
        with open(media.image(media._Turn(store, "turn", "digest"), "a crate", refs, "one")["path"], "rb") as made:
            return made.read()

    def workshop():
        with open(media.workshop(store, {"scope": "vfx", "turnId": "t"}, "image", "a crate")["path"], "rb") as made:
            return made.read()

    return {"a step": step, "a step with a reference": lambda: step(concept), "a workshop": workshop, "four views": views,
            "a concept draft": draft, "a single picture": lambda: media.configured_image(store, "a crate")["imageBytes"],
            }[request.param]


@pytest.mark.parametrize("away", AWAY, ids=repr)
def test_a_picture_that_cannot_be_downloaded_is_an_error_and_the_retry_draws_a_new_one(network, ask, away):
    network.host = away
    reason = f"HTTP {away}" if isinstance(away, int) else str(away)
    for tries in (1, 2):
        with pytest.raises(Problem, match=f"没有下载下来（{reason}）"):
            ask()
        assert len(network.drawn) == tries and len(network.fetched) == 3 * tries
    network.host = None
    assert Image.open(io.BytesIO(ask())).size == (2048, 2048)
    assert len(network.drawn) == 3 and network.fetched[-1] == "https://pictures.example.invalid/3.png"


def test_a_short_interruption_of_the_download_stops_nothing(network, ask):
    network.host = [httpx.ConnectError("no route"), 502, None]
    assert ask() and len(network.drawn) == 1 and len(network.fetched) == 3


def test_a_picture_that_is_here_is_not_handed_out_again(store, network):
    """The same words a second time ask for another picture."""
    for number in (1, 2):
        media.configured_image(store, "a crate")
        assert len(network.drawn) == number


@pytest.mark.parametrize("status", [403, 404, 410])
def test_an_address_that_is_refused_for_good_is_not_tried_again(store, network, status):
    network.host = status
    with pytest.raises(Problem, match=f"HTTP {status}"):
        media.configured_image(store, "a crate")
    assert len(network.fetched) == 1


@pytest.mark.parametrize("address", ["file:///etc/passwd", "http://pictures.example.invalid:none/1.png"])
def test_an_answer_that_is_no_address_is_an_error(network, address):
    with pytest.raises(Problem, match="没有下载下来"):
        net.fetch_picture(address)
    assert not network.fetched


def test_a_step_that_was_cut_off_while_downloading_asks_again(store, network):
    turn = media._Turn(store, "turn", "digest")
    network.host = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        media.image(turn, "a crate", (), "one")
    network.host = None
    assert media.image(turn, "a crate", (), "one") and len(network.drawn) == 2


def test_after_a_failed_download_the_channel_that_is_set_up_now_draws(store, network):
    turn = media._Turn(store, "turn", "digest")
    network.host = httpx.ConnectError("no route")
    with pytest.raises(Problem):
        media.image(turn, "a crate", (), "one")
    channels.delete_ai_provider(store, "own")
    channel(store, "other")
    network.host = None
    assert media.image(turn, "a crate", (), "one")["media"]["provider"] == "other"
    assert [address.split("/")[2] for address in network.drawn] == ["own.example.invalid", "other.example.invalid"]


def test_a_picture_tool_that_answers_with_an_address_is_treated_the_same(store, network, monkeypatch):
    channels.delete_ai_provider(store, "own")
    channels.configure_ai_provider(store, "mcp_image", base_url="https://tool.example.invalid/mcp", model="draw", enabled=True)
    asked = []

    def call(coroutine):
        coroutine.close()
        asked.append("draw")
        block = SimpleNamespace(type="text", text='{"result": {"url": "https://pictures.example.invalid/9.png"}}')
        return "draw", ai_keys._extract_mcp_image(SimpleNamespace(content=[block]))

    monkeypatch.setattr(ai_keys, "_run_coro_sync", call)
    network.host = httpx.ConnectError("no route")
    with pytest.raises(Problem, match="没有下载下来（no route）"):
        media.configured_image(store, "a crate")
    network.host = None
    made = media.configured_image(store, "a crate")
    assert made["imageBytes"] == DRAWN and made["model"] == "mcp:draw" and asked == ["draw", "draw"]
