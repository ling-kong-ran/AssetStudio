"""Whether the client shows plans and credits is the operator's switch, as the cloud's public catalogue sends it."""
from __future__ import annotations

from pathlib import Path

import pytest

from core_daemon import cloud_client, commercial
from core_daemon.ai import channels
from core_daemon.store import Store


@pytest.mark.parametrize("sent, shown", [({}, False), ({"subscriptionOpen": False}, False), ({"subscriptionOpen": True}, True)])
def test_the_client_follows_the_switch_whatever_plans_are_listed(tmp_path: Path, monkeypatch, sent: dict, shown: bool) -> None:
    store = Store(tmp_path / "data")
    assert commercial.get_commercial_status(store)["subscriptionOpen"] is False  # nothing heard from the cloud yet
    monkeypatch.setattr(cloud_client, "call", lambda *a, **k: {"plans": [{"id": "commercial", "commercial": True}], **sent})
    assert cloud_client._plans_from_cloud(store) is None
    assert commercial.get_commercial_status(store)["subscriptionOpen"] is shown


def test_closing_it_again_reaches_a_client_that_saw_it_open(tmp_path: Path, monkeypatch) -> None:
    store = Store(tmp_path / "data")
    for value in (True, False):
        monkeypatch.setattr(cloud_client, "call", lambda *a, value=value, **k: {"plans": [], "subscriptionOpen": value})
        cloud_client._plans_from_cloud(store)
        assert commercial.get_commercial_status(store)["subscriptionOpen"] is value


def test_every_price_is_for_something_a_channel_can_do() -> None:
    assert sorted(p["capability"] for p in commercial.HOSTED_PRICES) == sorted(channels.VALID_CAPABILITIES)
