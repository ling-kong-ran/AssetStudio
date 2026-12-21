"""Blender availability probe shared by the backend tests."""
from core_daemon.production import ProductionError, find_blender_executable


def has_blender() -> bool:
    """True when a local Blender is discoverable; never raises, so test modules still collect without it."""
    try:
        return bool(find_blender_executable())
    except ProductionError:
        return False
