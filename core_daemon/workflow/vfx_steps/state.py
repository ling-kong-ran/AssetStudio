"""State of the VFX graph. Files are referenced by path; the design itself is small JSON and lives in the state."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class VfxState(TypedDict, total=False):
    # input
    batchItems: list[dict[str, Any]]
    batchResults: list[dict[str, Any]]
    batchFirst: int
    briefFields: dict[str, str]
    prompt: str
    name: str
    kind: str
    category: str | None
    color: str
    mode: str
    engines: list[str]
    textureLayers: list[str] | None
    references: list[str]
    mediaChannel: str
    manualEdit: bool
    previousMotionPath: str
    draft: bool
    inspection: dict[str, Any]
    frozen: dict[str, Any]
    # Production decisions kept independently of the rendered asset.
    brief: dict[str, Any]
    intent: dict[str, Any]
    schedule: dict[str, Any]
    layoutBase: dict[str, Any]
    blocking: dict[str, Any]
    timingEdits: dict[str, Any]
    materialReport: dict[str, Any]
    composition: dict[str, Any]
    # design
    graph: dict[str, Any]
    plan: dict[str, Any]
    revision: str
    planRound: int
    # textures: {layerId: {"textureId", "path", "label", "source"}}
    textures: dict[str, Any]
    atlasRedraw: dict[str, str]
    invalidatedSlots: list[str]
    # Images and local technical measurements for this version.
    preview: dict[str, Any]
    # User revisions
    reviewRound: int
    history: Annotated[list[dict[str, Any]], operator.add]
    # delivery
    baked: dict[str, Any]
    native: list[dict[str, Any]]
    passed: bool
