"""Local client guard (the open-source client never runs the closed cloud server)."""
from __future__ import annotations

from fastapi import APIRouter


def is_cloud_mode() -> bool:
    return False


def is_cloud_dev_mode() -> bool:
    return False


def require_cloud_dev_loopback(host: str) -> None:
    return None


def create_cloud_router(store: object) -> APIRouter:
    return APIRouter()
