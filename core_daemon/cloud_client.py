"""Local-only open-source router stub (zero cloud account/billing routes)."""
from __future__ import annotations

from fastapi import APIRouter


def load_shell_secrets() -> None:
    return None


def create_local_router() -> APIRouter:
    return APIRouter()
