"""Whether the client shows plans and credits is the operator's switch, as the cloud's public catalogue sends it."""
from __future__ import annotations

from pathlib import Path

import pytest

from core_daemon import cloud_client, commercial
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


def test_without_an_answer_of_the_cloud_there_are_no_plans_no_packs_and_no_figures(tmp_path: Path, monkeypatch) -> None:
    """A price or an allowance the app brings along would be shown as an offer the moment subscriptions open."""
    store = Store(tmp_path / "data")
    for shown in (commercial.get_commercial_status(store), commercial.get_catalog_metrics(store)):
        assert shown["plans"] == [] and shown["creditPacks"] == [] and shown["subscriptionOpen"] is False
    assert commercial.get_commercial_status(store)["entitlements"]["creditDiscount"] == 1.0
    assert commercial.compute_entitlements("commercial")["creditDiscount"] == 1.0

    plan, pack = {"id": "p", "commercial": True, "priceUsd": 3}, {"id": "k", "credits": 5}
    for plans, packs in (([plan], [pack]), ([plan], []), ([], [])):  # the last answer counts, also when it takes things away
        monkeypatch.setattr(cloud_client, "call", lambda *a, sent=(plans, packs), **k: {"plans": sent[0], "creditPacks": sent[1]})
        assert cloud_client._plans_from_cloud(store) is None
        for shown in (commercial.get_commercial_status(store), commercial.get_catalog_metrics(store)):
            assert (shown["plans"], shown["creditPacks"]) == (plans, packs)
