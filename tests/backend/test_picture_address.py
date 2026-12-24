"""A provider may answer with the address of the picture instead of the picture. It is made and billed by then: whatever happens
to the download, nothing is ordered a second time without a person.

Nothing leaves this computer: an HTTP client that never connects stands in for the network.
"""
import io
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from core_daemon import agent_cli, ai_keys, concept_drafts, concept_guide, media, turnaround_draw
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
    """`paid`: the orders. `host`: what the host of the pictures does, an exception, a status or None for the picture."""
    seen = SimpleNamespace(paid=[], fetched=[], host=None)
    real = httpx.Client

    def handle(request):
        if request.method == "POST":
            seen.paid.append(str(request.url))
            return httpx.Response(200, json={"data": [{"url": f"https://pictures.example.invalid/{len(seen.paid)}.png"}]})
        seen.fetched.append(str(request.url))
        host = seen.host.pop(0) if isinstance(seen.host, list) else seen.host
        if isinstance(host, BaseException):
            raise host
        return httpx.Response(host or 200, content=b"" if host else DRAWN)

    monkeypatch.setattr(httpx, "Client", lambda **options: real(transport=httpx.MockTransport(handle), **options))
    monkeypatch.setattr(ai_keys, "FETCH_PAUSES", (0, 0))
    channel(store)
    return seen


def channel(store, name="own"):
    ai_keys.configure_ai_provider(store, name, enabled=True, api_key="sk-test", capability="image", protocol="openai_image", name=name,
                                  base_url=f"https://{name}.example.invalid/v1", model="painter")


@pytest.fixture
def concept(tmp_path):
    path = tmp_path / "concept.png"
    Image.new("RGB", (600, 600), "white").save(path)
    return path


@pytest.fixture(params=["a step", "a step with a reference", "a workshop", "four views", "a concept draft", "a caller without a receipt"])
def ask(request, store, concept, tmp_path, monkeypatch):
    """Every way a picture is asked for, as a function that asks for the same one each time."""
    monkeypatch.setattr(concept_guide, "check", lambda *a, **k: {"ok": True, "findings": [], "vision": {"used": True}})
    monkeypatch.setattr(agent_cli, "get_live_turn", lambda *_: {"status": "running", "scope": "vfx", "retryCount": 0})
    monkeypatch.setattr(agent_cli, "append_turn_event", lambda *_: None)
    kept = [None]

    def views():
        sheet = tmp_path / "sheet.png"
        turnaround_draw.draw(store, concept, "four views", sheet, kept[0], lambda asked, drawn: kept.__setitem__(0, asked), project=None)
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
            "a concept draft": draft, "a caller without a receipt": lambda: media.configured_image(store, "a crate")["imageBytes"],
            }[request.param]


@pytest.mark.parametrize("away", AWAY, ids=repr)
def test_a_picture_that_cannot_be_downloaded_now_is_fetched_by_the_retry(network, ask, away):
    network.host = away
    for tries in (3, 6):
        with pytest.raises(Problem, match="不会再次计费") as stopped:
            ask()
        assert stopped.value.code == "PICTURE_WAITING" and len(network.fetched) == tries
    network.host = None
    assert Image.open(io.BytesIO(ask())).size == (2048, 2048)
    assert len(network.paid) == 1 and set(network.fetched) == {"https://pictures.example.invalid/1.png"}


def test_a_short_interruption_of_the_download_stops_nothing(network, ask):
    network.host = [httpx.ConnectError("no route"), 502, None]
    assert ask() and len(network.paid) == 1 and len(network.fetched) == 3


def test_a_picture_that_is_here_is_not_handed_out_again(store, network):
    """The same words a second time ask for another picture."""
    for number in (1, 2):
        media.configured_image(store, "a crate")
        assert len(network.paid) == number


@pytest.mark.parametrize("status", [403, 404, 410])
def test_a_picture_whose_address_is_refused_for_good_is_left_to_the_person(store, network, concept, tmp_path, status):
    network.host = status
    turn = media._Turn(store, "turn", "digest")
    with pytest.raises(Problem, match=f"HTTP {status}.*再次计费") as stopped:
        media.image(turn, "a crate", (), "one")
    assert stopped.value.code == "PICTURE_LOST" and len(network.fetched) == 1, "asking such an address again is no use"
    assert media.lost(turn, "image_channel", "one"), "a step asks the person before it draws again"
    with pytest.raises(Problem) as again:
        media.image(turn, "a crate", (), "one")
    assert again.value.code == "MEDIA_PENDING" and len(network.paid) == 1

    kept = [None]
    for _ in range(2):
        with pytest.raises(Problem, match="再次计费") as unknown:
            turnaround_draw.draw(store, concept, "four views", tmp_path / "sheet.png", kept[0], lambda asked, drawn: kept.__setitem__(0, asked),
                                 project=None)
        assert unknown.value.code == "IMAGE_OUTCOME_UNKNOWN" and len(network.paid) == 2


def test_a_step_that_was_cut_off_while_downloading_fetches_the_picture(store, network):
    """The computer went off: nobody is asked about a picture whose address is known."""
    turn = media._Turn(store, "turn", "digest")
    network.host = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        media.image(turn, "a crate", (), "one")
    assert media.asked(turn, "image_channel", "one") and not media.lost(turn, "image_channel", "one")
    network.host = None
    assert media.image(turn, "a crate", (), "one") and len(network.paid) == 1


def test_another_channel_ends_the_wait_for_a_host_that_never_answers(store, network):
    """A relay may answer with an address nobody can reach. The retry still looks for the picture first."""
    turn = media._Turn(store, "turn", "digest")
    network.host = httpx.ConnectError("no route")
    with pytest.raises(Problem):
        media.image(turn, "a crate", (), "one")
    ai_keys.delete_ai_provider(store, "own")
    channel(store, "other")
    with pytest.raises(Problem) as stopped:
        media.image(turn, "a crate", (), "one")
    assert stopped.value.code == "PICTURE_LOST" and media.lost(turn, "image_channel", "one") and len(network.paid) == 1
    media.forget(turn, "image_channel", "one")  # a person agreed
    network.host = None
    assert media.image(turn, "a crate", (), "one")
    assert [address.split("/")[2] for address in network.paid] == ["own.example.invalid", "other.example.invalid"]


def test_a_picture_tool_that_answers_with_an_address_is_treated_the_same(store, network, monkeypatch):
    ai_keys.delete_ai_provider(store, "own")
    ai_keys.configure_ai_provider(store, "mcp_image", base_url="https://tool.example.invalid/mcp", model="draw", enabled=True)
    asked = []

    def call(coroutine):
        coroutine.close()
        asked.append("draw")
        block = SimpleNamespace(type="text", text='{"result": {"url": "https://pictures.example.invalid/9.png"}}')
        return "draw", ai_keys._extract_mcp_image(SimpleNamespace(content=[block]))

    monkeypatch.setattr(ai_keys, "_run_coro_sync", call)
    network.host = httpx.ConnectError("no route")
    with pytest.raises(Problem) as stopped:
        media.configured_image(store, "a crate")
    assert stopped.value.code == "PICTURE_WAITING"
    network.host = None
    made = media.configured_image(store, "a crate")
    assert made["imageBytes"] == DRAWN and made["model"] == "mcp:draw" and asked == ["draw"]
