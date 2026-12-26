"""State of the 3D modelling graph and its child graphs.

Files are referenced by path and live in versioned folders made by `context().new_dir()`; the state only
holds paths, hashes and small reports, so a checkpoint stays small.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

Backend = str  # "blender", or a site of `provider_login.SITES`
FormType = Literal["organic", "hard_surface"]  # what the words mean: plan.FORM_TYPE_MEANING
AssetType = Literal["rigid_assembly", "organic_character", "cutout_foliage"]


def merge(old: dict | None, new: dict | None) -> dict:
    """Reducer for maps keyed by component id. Fields of one component are merged, not replaced."""
    result = {**(old or {})}
    for key, value in (new or {}).items():
        if value is None:  # Explicit invalidation of one obsolete artifact, not a partial update.
            result.pop(key, None)
            continue
        before = result.get(key)
        result[key] = {**before, **value} if isinstance(before, dict) and isinstance(value, dict) else value
    return result


def replace_artifacts(old: dict | None, new: dict | None) -> dict:
    """Drawing and build children return whole artifacts. Keep siblings but never mix revisions of one file."""
    return {k: v for k, v in {**(old or {}), **(new or {})}.items() if v is not None}


replace_sheets = replace_artifacts


class Placement(TypedDict, total=False):
    id: str
    centerYUp: list[float]
    sizeYUp: list[float]
    rotationYDeg: float
    rotationXDeg: float
    rotationZDeg: float
    mirrorX: bool
    imageBox: list[float]            # normalised bounds of this particular visible instance


class ComponentSpec(TypedDict, total=False):
    """One part TYPE. Equal parts are one spec with several placements and are built once."""

    id: str
    label: str
    assembly: str                    # the larger unit it belongs to, e.g. "north_wall"
    description: str
    details: list[str]
    material: str                    # surface description from this plan
    placements: list[Placement]
    mountOn: list[str]
    embedIn: list[str]               # explicitly permitted intersections
    thin: bool                       # thin structures may need a different far LOD
    primitive: str | None            # one unambiguous geometric primitive, otherwise omitted
    cropSufficient: bool             # explicit evidence that no extra view is required
    inferred: list[str]              # sides that the concept does not show and the AI made up
    joint: dict[str, Any] | None
    formType: FormType               # how its surface runs; not in models planned before there was this field
    backend: Backend | None
    # {"by": "user"|"request"|"form"|"agent", "reason", "tried", "available", "switch", "out": {site: why it was left}}
    backendChoice: dict[str, Any]
    cropBox: list[float]             # [left, top, right, bottom] of one clear instance, 0..1 of the concept image
    cropPath: str | None             # enlarged crop of this part from the concept image
    triangleBudget: int


class Sheet(TypedDict, total=False):
    path: str
    sha256: str
    check: dict[str, Any]            # result of `sheetcheck`
    verdict: dict[str, Any]          # result of `blueprint`: {"accept", "issues", "details"}
    given: bool                      # the user's own sheet of the whole model: checked, never redrawn
    cropPath: str | None
    approved: bool                   # a person or the judge allowed progress
    verified: bool                   # both visual and program checks actually passed
    direct: bool                     # no sheet: built from the crop of the concept
    attempts: int
    feedback: str | None


class Part(TypedDict, total=False):
    """Result of one component build run."""

    assetId: str
    glbPath: str
    sha256: str
    scriptPath: str | None
    materials: dict[str, Any] | None
    checks: dict[str, Any]
    review: dict[str, Any]           # {"accept", "score", "issues"}
    renders: dict[str, str]
    backend: Backend
    attempts: int
    accepted: bool                   # a person took this very version: no other one takes its place
    singlePath: str | None           # the one picture of the part that a model website was given
    chosenBackend: Backend           # only when a person chose the builder: it holds for a rework of the part too


class Model3DState(TypedDict, total=False):
    # input, completed by `intake`
    name: str                        # given by a person, else the `title`
    title: str | None                # the planner's name for the model
    prompt: str
    conceptPath: str | None
    sheetPath: str | None            # a ready four-view sheet given by the user
    pictures: list[dict[str, Any]]   # {"path", "seconds"}: what the person gave besides, for every step that asks a model
    referencesPath: str | None       # the concept and all of them on one sheet, for the person
    forceFourViews: bool             # new concepts/text: require a sheet per part type, even unattended
    sourceAssetId: str | None        # edit / import: the model to start from
    parts: list[str]                 # edit: selected part names
    inputKind: Literal["concept", "sheet", "text", "edit", "model"]
    assetType: AssetType | None      # None until the split planner chooses it for a new model; then kept
    platform: Literal["pc", "mobile"]
    engines: list[str]
    projectPath: str | None

    # planning
    budget: dict[str, Any]           # {"maxTriangles", "category", "platform", "reason"}
    targetLength: float              # metres, longest side of the whole model
    camera: dict[str, Any]           # estimated camera of the concept image
    components: Annotated[dict[str, ComponentSpec], merge]
    order: list[str]
    partLimit: int | None            # the limit of part types, when the plan uses all of them
    planNotes: str                   # the AI's own remarks on its plan
    modulePlan: dict[str, Any] | None  # shared palette and structural group titles
    planFeedback: str | None         # what a person wants changed in the plan
    planRound: int
    sheets: Annotated[dict[str, Sheet], replace_sheets]
    redraw: list[str]                # component ids to draw (again)
    manifestPath: str | None         # contracts/manifest.json
    blockout: dict[str, Any]         # {"glbPath", "overlayPath", "iou", "passed", "issues"}
    foregroundEdit: dict[str, Any]
    inspectionVersions: list[dict[str, Any]]
    layoutPrior: dict[str, Any] | None  # previous measured layout during an automatic placement revision

    # high poly
    built: Annotated[dict[str, Part], replace_artifacts]
    rebuild: list[str]               # component ids to build (again)
    buildFeedback: dict[str, str]
    circled: list[str]               # the views on which the person circled what they mean when they sent parts back
    buildFromByPart: dict[str, str]
    buildFrom: str                   # first node of a rebuild: "shape", "mat" or "maps"
    reviewRound: int
    personRound: int                 # the last review round in which a person asked for a change
    assembly: dict[str, Any]         # {"glbPath", "assetId", "owners", "triangles"}
    interfaces: dict[str, Any]
    renders: dict[str, str]
    verdict: dict[str, Any]          # whole model review {"accept", "score", "issues", "missing"}
    bestAssembly: dict[str, Any]     # best scoring assembly so far

    # delivery
    master: dict[str, Any]           # Immutable project and exchange files, preview and retained construction.
    deriveFromMaster: bool
    repaired: dict[str, Any]
    low: dict[str, Any]              # {"path", "triangles", "retopo": bool}
    lowUV: dict[str, Any]
    baked: dict[str, Any]
    lods: dict[str, Any]
    colliders: dict[str, Any]
    qa: dict[str, Any]
    rigReport: dict[str, Any]
    qaRound: int
    package: dict[str, Any]
    engine: dict[str, Any]           # {"verified": bool, "reason", "screenshots"}

    edits: list[dict[str, Any]]
    passed: bool                     # False: kept and shown, but marked as below the bar
    history: Annotated[list[dict[str, Any]], operator.add]


class SheetState(TypedDict, total=False):
    """Child run: one drawing."""

    component: ComponentSpec
    forceFourViews: bool
    conceptPath: str
    pictures: list[dict[str, Any]]
    prompt: str
    sheet: Sheet
    round: int


class PartState(TypedDict, total=False):
    """Child run: one component."""

    component: ComponentSpec
    contract: dict[str, Any]
    sheet: Sheet
    conceptPath: str | None
    pictures: list[dict[str, Any]]
    assetType: AssetType
    platform: str
    request: str | None              # what this build has to change: an edit, or what the review of the whole found
    feedback: str | None             # what was wrong with the last version of this very run
    refused: dict[str, Any]          # that version: {"attempts", "renders"}
    assemblyComparison: str          # the concept beside the whole model, when its review sent this part back
    circled: list[str]               # the views of the whole model on which the person circled what they mean
    start: Literal["shape", "mat", "maps", "uv"]
    previous: Part | None
    assemblyRevision: int           # Parent review round, zero for first builds and standalone edits

    backend: Backend
    tried: list[str]
    ready: bool                      # an agent can start on the chosen model website
    singlePath: str | None           # the one picture of the part that it is given
    shape: dict[str, Any]            # {"glbPath", "scriptPath", "triangles", "parts"}
    unwrapped: dict[str, Any]
    materials: dict[str, Any] | None
    textured: dict[str, Any]
    checks: dict[str, Any]
    review: dict[str, Any]
    renders: dict[str, str]
    attempt: int
    best: Part | None
