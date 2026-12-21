"""Local-only built-in skill store for AssetStudio Open Source."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter


def create_local_router() -> APIRouter:
    router = APIRouter()

    @router.get("/skills/status")
    def skills_status():
        return {"ok": True, "mode": "open_source", "cloudSync": False}

    return router


def start_background_update_check(*args: Any, **kwargs: Any) -> None:
    return None


def get_override(skill_name: str, chapter: str | None = None) -> str | None:
    return None


def resolve_official_skill(skill_name: str) -> Path | None:
    return None


def applicable_lessons_for_chapter(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    return []


def format_lessons_section(lessons: list[dict[str, Any]]) -> str:
    return ""


def add_lesson(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"ok": True, "stored": False}


def record_outcome(*args: Any, **kwargs: Any) -> None:
    return None
