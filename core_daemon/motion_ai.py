"""Motion AI backend availability reporting and adapter status.

Keyword-based catalog splicing has been retired: custom motions are authored explicitly
by the Agent (IK/FK keyframes via ``keyframe_build``), selected by explicit ``presetId`` /
``sequence``, generated through pluggable T2M adapters (``motion_t2m``), or extracted from
reference videos via pluggable 3D mocap backends (``motion_mocap``).
"""
from __future__ import annotations

import importlib.util
from typing import Any

from . import motion_mocap, motion_t2m
from .store import Store


def get_ai_engine_status(store: Store | None = None) -> dict[str, Any]:
    """Return availability status of motion authoring and video-mocap AI backends."""
    has_scipy = importlib.util.find_spec("scipy") is not None
    t2m_status = motion_t2m.get_registry_status(store)
    mocap_providers = motion_mocap.list_backends()
    gvhmr_entry = next((p for p in mocap_providers if p["id"] == "gvhmr"), None)
    gvhmr_ok = bool(gvhmr_entry and gvhmr_entry.get("available"))

    return {
        "textToMotion": t2m_status,
        "videoMocap": {
            "active": motion_mocap.active_backend_id(),
            "providers": mocap_providers,
            "scipySmoothing": has_scipy,
            "gvhmrAvailable": gvhmr_ok,
        },
    }
