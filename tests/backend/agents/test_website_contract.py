"""What the daemon and the desktop app say to each other about a model website.

helpers/fixtures/website_contract.json has one example of every command and refusal. The tests of the desktop app read it too, so an
example that no longer fits `website_task` means that the two sides have come apart.
"""

import base64
import io
import json
import types
import typing
from urllib.parse import urlsplit

from PIL import Image
from places import HELPERS, ROOT

from core_daemon import provider_login, website_task
from core_daemon.store import PROVIDER_COMMANDS, Store

CONTRACT = json.loads((HELPERS / "fixtures/website_contract.json").read_text(encoding="utf-8"))
ENVELOPE = {"type", "provider", "task", "action"}


def fits(value, kind) -> bool:
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin is list:
        return isinstance(value, list) and all(fits(item, args[0]) for item in value)
    if origin is typing.Literal:
        return value in args
    if origin in (typing.Union, types.UnionType):
        return any(fits(value, arg) for arg in args)
    if typing.is_typeddict(kind):
        hints = typing.get_type_hints(kind)
        return isinstance(value, dict) and set(value) == set(hints) and all(fits(value[key], hints[key]) for key in hints)
    if kind is type(None):
        return value is None
    return type(value) is kind or (kind is float and type(value) is int)


def body_of(reply: dict, *also: str) -> dict:
    return {key: value for key, value in reply.items() if key not in {"ok", *also}}


def check_command(command: dict) -> None:
    must, may = website_task.COMMANDS[command["action"]]
    fields = set(command) - ENVELOPE
    assert command["type"] in PROVIDER_COMMANDS and command["provider"] in provider_login.SITES
    assert set(must) <= fields <= {*must, *may}, command
    if place := fields & set(website_task.PLACE):
        assert place in ({"element"}, {"x", "y"}) and "view" in fields, command
    else:
        assert "x" not in may or command["action"] == "scroll", command
    assert "task" in command or command["action"] in ("session", "look")
    assert command.get("key", "Enter") in website_task.KEYS
    assert command.get("direction", "up") in website_task.DIRECTIONS
    assert 0 <= command.get("seconds", 0) <= website_task.STATE_S


def test_a_command_and_its_reply(subtests):
    for example in CONTRACT["commands"]:
        with subtests.test(example["command"]["action"]):
            command, reply = example["command"], example["reply"]
            check_command(command)
            assert reply["ok"] is True
            action = command["action"]
            if action == "state":
                assert type(reply["changed"]) is bool and fits(body_of(reply, "changed"), website_task.Page)
            elif action == "session":
                assert body_of(reply).keys() == {"hasCookies"} and type(reply["hasCookies"]) is bool
            elif action == "release":
                assert body_of(reply) == {}
            else:
                assert ("sent" in reply) is (action in website_task.SENDS) and reply.get("sent", True) is True
                assert fits(body_of(reply, "sent"), website_task.View), reply


def test_a_refusal(subtests):
    for example in CONTRACT["refusals"]:
        with subtests.test(example["reply"]["code"]):
            command, reply = example["command"], example["reply"]
            if reply["code"] != "BAD_COMMAND":
                check_command(command)
            assert reply["ok"] is False and reply["error"]
            assert ("sent" in reply) is (command["action"] in website_task.SENDS)
            shown = body_of(reply, "code", "error", "sent")
            if reply["code"] in website_task.WITHOUT_VIEW:
                assert shown == {}
            else:
                assert fits(shown, website_task.View), reply


def test_there_is_an_example_of_everything():
    assert {e["command"]["action"] for e in CONTRACT["commands"]} == set(website_task.COMMANDS)
    assert {e["reply"]["code"] for e in CONTRACT["refusals"]} == set(website_task.ERRORS)
    assert not {e["reply"]["code"] for e in CONTRACT["faults"]} & set(website_task.ERRORS)
    assert not any("sent" in e["reply"] for e in CONTRACT["faults"])


def test_the_examples_are_one_story():
    """An agent acts on the latest view, and a point lies inside its picture."""
    latest = None
    for example in CONTRACT["commands"]:
        command, reply = example["command"], example["reply"]
        if "view" in command:
            assert command["view"] == latest["view"], command
        if "element" in command:
            assert command["element"] in [element["n"] for element in latest["elements"]]
        if "x" in command:
            picture = latest["screenshot"]
            assert 0 <= command["x"] < picture["width"] and 0 <= command["y"] < picture["height"]
        if "view" in reply:
            latest = reply
            assert [element["n"] for element in latest["elements"]] == list(range(1, len(latest["elements"]) + 1))
        if picture := reply.get("screenshot"):
            image = Image.open(io.BytesIO(base64.b64decode(picture["jpeg"])))
            assert (image.format, image.size) == ("JPEG", (picture["width"], picture["height"]))


def test_the_queue_carries_every_example(tmp_path):
    store = Store(tmp_path / "store")
    examples = [*CONTRACT["commands"], *CONTRACT["refusals"], *CONTRACT["faults"]]
    for number, example in enumerate(examples):
        store.submit(f"example_{number}", example["command"], provider=True)
        assert store.claim("window", consumer="workspace") is None
        job = store.claim("desktop", consumer="provider")
        assert job["command"] == example["command"]
        done = store.ack(job["id"], "desktop", job["lease"], example["reply"])
        assert done == {"id": job["id"], "status": "succeeded" if example["reply"]["ok"] else "failed", "result": example["reply"]}


def test_the_agent_is_told_how_earlier_sessions_ended():
    first, later = CONTRACT["briefs"]
    for brief in (first, later):
        assert fits(brief, website_task.Brief), brief
        assert brief["file"] or brief["description"]
        times = [time for session in brief["earlier"] for time in (session["began"], session["ended"]) if time is not None]
        assert [brief["began"], *times, brief["now"]] == sorted([brief["began"], *times, brief["now"]])
        for session in brief["earlier"]:
            assert (session["what"] is not None) is (session["kind"] == "needs_person")
            assert session["ended"] is not None or session["kind"] == "broke_off"
    assert first["earlier"] == [] and later["earlier"][0]["began"] == later["began"]


def test_the_open_websites_are_listed_by_id():
    for window in CONTRACT["windows"]:
        assert fits(window, typing.TypedDict("Window", {"provider": str, "name": str, "visible": bool, "working": bool}))
        assert window["name"] == provider_login.SITES[window["provider"]]["label"]


def test_the_list_of_websites_is_complete_and_shipped():
    for site in provider_login.SITES.values():
        assert set(site) == {"label", "url", "domain"}
        url = urlsplit(site["url"])
        assert url.scheme == "https" and (url.hostname == site["domain"] or url.hostname.endswith("." + site["domain"]))
    # Read by the packed desktop app too, which does not start without it. test_agent_skills.py checks what the packed daemon gets.
    assert '"core_daemon/data/websites.json"' in (ROOT / "build/electron-builder.cjs").read_text(encoding="utf-8")
