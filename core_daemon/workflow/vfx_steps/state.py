"""State of the VFX graph. Every checkpoint keeps the whole state, so pictures are paths here: `graph` holds its
textures without their bytes and `textures` says where these lie. `meshFiles` references the unchanged mesh payloads. A design that came from a paid preset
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
    modelIds: list[str]  # library meshes selected by the person, in input order
    libraryModels: dict[str, dict[str, Any]]  # explicit source id -> immutable identity and bounds, filtered per task
    pictures: list[dict[str, Any]]  # references: {"path", "seconds"}, a moment of a video also {"film"}: the video itself; one of `concept` {"at"}
    concept: list[dict[str, Any]]  # what words alone asked for, drawn before the design, in the order in which they are drawn: {"id", "seconds", "prompt", "path"}
    profile: dict[str, Any]
    referenceChecks: list[dict[str, Any]]
    assembly: dict[str, Any]
    repairs: dict[str, Any]  # components under revision, with only their own prior result and request
    dependencyViews: dict[str, str]  # declared prerequisite id -> path of its rendered timeline
    assemblyView: dict[str, Any]  # last assembled render and relevant annotated frames, no other sessions
    renderParts: dict[str, Any]  # private immutable sources of approved direct prerequisites
    components: dict[str, Any]
    componentContract: dict[str, Any]  # of a component alone: the shared design and the layers it has to make
    localIds: dict[str, str]  # composition layer id -> id in the owning task
    targeted: bool  # every comment names a specific layer and there is no additional global request
    members: dict[str, str]  # of an effect made of components: which one every layer belongs to, also layers that are gone by now
    gasRuns: dict[str, Any]
    referencesPath: str | None  # all of them on one sheet, when there are several
    # The marked effect as it stood in the scene, and the only layers of it that may change; None: all of it.
    placed: str
    own: list[str] | None
    stood: dict[str, Any]  # first revision only: scene appearance, or the retained component's own review evidence
    request: str  # what it was once made from
    # The effect: name, category, colour, the paid preset it came from (`originPreset`), if any, and its design.
    effect: dict[str, Any]
    graph: dict[str, Any]
    meshFiles: dict[str, dict[str, str]]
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
    previousClip: dict[str, Any] | None  # original-rate film of the version the person just saw
    screened: dict[str, Any] | None  # last version shown, when different from best and needed for a new camera take
    frameNotes: list[dict[str, Any]]  # explicit zero-based frame numbers of that version, with the person's words
    # Every version that was looked at, one after another: {"version"}, and from the second one on what came out against the best one before it:
    # {"against", "nearer": the number of the one that won, None when it is undecided, "why", "worse": what the other one does better, or None}
    looks: list[dict[str, Any]]
    best: dict[str, Any]  # the one that won last, or the later one when it was undecided: `steps.VERSION`
    before: dict[str, Any] | None  # the version that the last round with the references changed, while its parts are not held to the checks
    lost: str | None  # a file with the changes of `best` that lost against it: [{"change", "why", "better", "version": None for a part that the checks took out}]
    # Outcome
    draft: bool
    approved: str
    delivered: dict[str, Any]
    history: Annotated[list[dict[str, Any]], operator.add]
