"""Open-source mode status provider (all local workshops and exports unlocked)."""
from __future__ import annotations

from typing import Any

from .store import Store


PRICING_PLANS: list[dict[str, Any]] = []
CREDIT_PACKS: list[dict[str, Any]] = []
HOSTED_PRICES: list[dict[str, Any]] = []


def licence_info(store: Store | None = None) -> dict[str, Any]:
    return {
        "mode": "open_source",
        "licence": "open-source",
        "licenceUntil": None,
        "commercial": True,
        "perpetualAfterMonths": 0,
    }


def get_commercial_status(store: Store | None = None) -> dict[str, Any]:
    return {
        "ok": True,
        "mode": "open_source",
        "plan": "open_source",
        "commercial": True,
        "licence": "open-source",
        "credits": 0,
        "account": {"signedIn": False, "displayName": "Local Creator"},
        "plans": [],
        "creditPacks": [],
        "hostedPrices": [],
    }


def get_catalog_metrics(store: Store | None = None) -> dict[str, Any]:
    return {
        "ok": True,
        "mode": "open_source",
        "plans": [],
        "brand": {"productName": "AssetStudio"},
    }
