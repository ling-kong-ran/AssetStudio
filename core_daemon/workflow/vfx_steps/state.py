"""State of the VFX graph. Every checkpoint keeps the whole state, so pictures are paths here: `graph` holds its
textures without their bytes and `textures` says where these lie. A design that came from a paid preset
(`effect.originPreset`) never lies on disk in clear: `sealed` names the file that holds it, with its own pictures, in place
of `graph`."""

from __future__ import annotations

import operator
from typing import Annotated, Any

from ..workshop_steps import WorkshopState


class VfxState(WorkshopState, total=False):
    # What was asked for. `category`, `color` and `name` are fixed by the user when they are there.
    category: str | None
    color: str | None
    name: str | None
    engines: list[str]
    pictures: list[dict[str, Any]]  # references: {"path", "seconds"}, a moment of a video also {"film"}: the video itself
    profile: dict[str, Any]
    referenceChecks: list[dict[str, Any]]
    assembly: str | dict[str, Any]
    components: dict[str, Any]
    componentContract: dict[str, Any]  # of a component alone: the shared design and the layers it has to make
    members: dict[str, str]  # of an effect made of components: which one every layer belongs to, also layers that are gone by now
    gasRuns: dict[str, Any]
    referencesPath: str | None  # all of them on one sheet, when there are several
    # The marked effect as it stood in the scene, and the only layers of it that may change; None: all of it.
    placed: str
    own: list[str] | None
    stood: dict[str, Any]  # until a design came of it, how it looks there: {"moments": as in `preview`, "unseen": why there are none}
    request: str  # what it was once made from
    # The effect: name, category, colour, the paid preset it came from (`originPreset`), if any, and its design.
    effect: dict[str, Any]
    graph: dict[str, Any]
    sealed: str
    textures: dict[str, Any]  # name in the design to {"path", "textureId", "source", "prompt"} and the place of a reference it was painted after, "cutout"; for a sealed one what was drawn here
    replaced: dict[str, str]  # name in the design to the picture that is painted anew because the design changed what it shows
    plan: dict[str, Any]
    # What the next pass has to change, and the step it begins with.
    change: str
    redraw: dict[str, str]
    goto: str
    rounds: dict[str, int]
    wishes: list[dict[str, Any]]  # what the person has asked for in words since: {"words", "after"}, the versions after number `after` have it
    # Pictures and measurements of the current version.
    preview: dict[str, Any]
    previousMotionPath: str
    looks: list[float]  # how far every version was from the reference video, one after another
    best: dict[str, Any]  # the nearest of them: `steps.VERSION`
    before: dict[str, Any] | None  # the version that the last round with the reference video changed, while its parts are not looked through
    tried: str | None  # a file with the changes of the nearest version that were tried and taken back: [{"change", "farther"}]
    # Outcome
    draft: bool
    approved: str
    delivered: dict[str, Any]
    history: Annotated[list[dict[str, Any]], operator.add]
