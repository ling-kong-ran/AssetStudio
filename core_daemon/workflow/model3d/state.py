"""State of the 3D modelling graph and its child graphs.

Files are referenced by path and live in versioned folders made by `context().new_dir()`; the state only
holds paths, hashes and small reports, so a checkpoint stays small.
"""

from __future__ import annotations

import json
import operator
from pathlib import Path
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from ...i18n import tr
from ...store import Problem, file_digest

Backend = str  # "blender", or a site of `provider_login.SITES`
FormType = Literal["organic", "hard_surface"]  # what the words mean: plan.FORM_TYPE_MEANING
AssetType = Literal["rigid_assembly", "organic_character", "cutout_foliage"]
# Intake saves a single concept for both. Keep the original input kind for retries
# and provenance, including runs that drew their concept from a video.
CONCEPT_INPUTS = ("concept", "text")
DRAWING_METHODS = ("picture", "projection")
DRAWING_CHOICE = (
    '"drawingMethod" selects the source of the independent four-view reference. '
    '"picture" generates a drawing from the references. Its cameras require visual confirmation, '
    'and constructing the mesh takes a separate design step. '
    '"projection" designs editable local solids, paths, cutouts and surface colours once. The renderer '
    'generates the four fixed cameras and any requested extra angles without image calls. It shows geometry '
    'and colour without painted textures or lighting effects. In modular construction, approved operations '
    'can also compile directly to the first high-resolution mesh. Both methods require four-view review '
    'and separate checks of the actual finished geometry and materials.'
)


def drawing_method(value):
    if value not in DRAWING_METHODS:
        raise ValueError(f'drawingMethod must be one of {", ".join(DRAWING_METHODS)}. {DRAWING_CHOICE}')
    return value


class ConceptSource(TypedDict):
    origin: Literal["supplied", "drawn", "sheet", "archived", "before"]
    sha256: str
    maskedFrom: NotRequired[str]


def concept_context(state: dict[str, Any]) -> str:
    """The primary drawing has a different role from the person's additional references."""
    source = state.get("conceptSource")
    scope = state.get("measurement")
    if source is None and scope is None:  # A prior checkpoint may not record the origin.
        return ""
    descriptions = {
        "supplied": "The supplied concept is the primary reference for the whole model.",
        "drawn": "The image model drew the whole-model concept for this request. The person's references are identified separately.",
        "sheet": "The whole-model concept is the oblique view extracted from the person's four-view sheet.",
        "archived": "The whole-model concept belongs to the earlier model. The placement boxes refer to it. New references describe the change.",
        "before": ("These are the whole assembly's views BEFORE editing. Compare with the requested result, not the original "
                   "where a change is specified. A newly added part has no counterpart in the original."),
    }
    try:
        path = Path(state["conceptPath"])
        digest = file_digest(path)
        if source is not None and digest != source["sha256"]:
            raise ValueError("concept SHA-256")
        context = descriptions[source["origin"]] if source else ""
        if scope is not None:
            if scope["source"] != "concept" or scope["conceptSha256"] != digest or state.get("foregroundEdit"):
                raise ValueError("measurement")
            context += (" The model foreground is measured within fractions [left,top,right,bottom] "
                        f"{scope['region']} of this frame. Content outside it provides context only.")
        if source and source.get("maskedFrom"):
            context += " The person edited its foreground mask."
        return "\n" + context + "\n"
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise Problem(422, tr("概念图或来源记录已变化，请从输入步骤重新生成"), code="WORKFLOW_BAD_INPUT") from exc


def modelling_brief(state: dict[str, Any]) -> str:
    """A drawing may omit requirements. Keep the original wording separate from local changes."""
    prompt = state.get("prompt")
    origin = concept_context(state)
    if (state.get("sheet") or {}).get("baseline"):
        origin += ("\nThe four views show the original component BEFORE editing. The requested result supersedes "
                   "any earlier details it changes. Verify the change against the user's instructions.\n")
    if state.get("request"):
        origin += "\nCurrent assignment for this part: " + json.dumps(state["request"], ensure_ascii=False) + "\n"
    if not prompt:
        return origin
    scope = "the selected parts" if state.get("inputKind") == "edit" else "the whole asset"
    return (origin + f"\nThe user's brief for {scope}, as text. The assigned scope and any later corrections still apply.\n"
            + json.dumps(prompt, ensure_ascii=False) + "\n")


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
    dependsOn: list[str]            # explicitly named parts whose completed geometry this task consumes
    drawingMethod: Literal["picture", "projection"]
    editSource: dict[str, Any]      # original mesh and revision assigned by the edit plan (null mesh for a new part)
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
    given: bool                      # supplied sheet of this single part
    componentId: str
    binding: str                     # part and exact source image, independent of duplicate placements
    baseline: str                    # SHA-256 of the pre-edit mesh, never taken from a candidate
    cropPath: str | None
    approved: bool                   # a person or the judge allowed progress
    verified: bool                   # both visual and program checks actually passed
    attempts: int
    feedback: str | None
    redrawViews: list[str]           # camera-only correction from this draft's own checklist
    drawingMethod: Literal["picture", "projection"]  # actual source of the current drawing
    draftSha256: str              # fingerprint of the transient projection mesh, never an accepted model
    draftSource: dict[str, str]   # editable operations, bound to this component and the exact reference board
    extraViews: dict[str, dict[str, str]]  # explicitly selected supplementary projection files and SHA-256
    oppositeViews: dict[str, dict[str, Any]]  # paired silhouette and enclosed-background measurements
    chooseMethod: bool             # a refused checkpoint predates source selection
    keepPanels: bool               # the reviewer requested only additional views of this drawing
    awaitingViews: list[str]       # still required when a new board fails the geometric checks


class Part(TypedDict, total=False):
    """Result of one component build run."""

    assetId: str
    glbPath: str
    sha256: str
    scriptPath: str | None
    scriptSha256: str              # the source registered for this geometry, including after a finish-only edit
    selectedBuild: str             # explicit source + model + drawing comparison receipt from a construction session
    finishInput: dict[str, str]    # UV source and checksum kept while this build can be sent back for a repaint
    constructionPath: str           # exact procedural operations and palette for this GLB
    constructionSha256: str
    finishIds: list[str]             # keys written on at least one generated face
    materialVersions: dict[str, str]  # temporary surface mark -> exact version whose pixels were applied
    geometrySourceSha256: str        # GLB supplying unmodified attributes and indices for this finish edit
    finishOnlyAttempts: int          # subset of attempts that demonstrably copied the verified mesh and UVs
    materials: dict[str, Any] | None
    checks: dict[str, Any]
    review: dict[str, Any]           # {"accept", "score", "issues"}
    renders: dict[str, str]
    backend: Backend
    attempts: int
    accepted: bool                   # a person took this very version: no other one takes its place
    singlePath: str | None           # the one picture of the part that a model website was given
    chosenBackend: Backend           # only when a person chose the builder: it holds for a rework of the part too
    viewReview: dict[str, Any]       # this GLB compared with its own four views
    pairedReview: dict[str, Any]     # first-build feature and camera evidence awaiting verification
    declinedReview: dict[str, Any]   # refusal of an earlier version kept after a failed technical retry


class Model3DState(TypedDict, total=False):
    # input, completed by `intake`
    name: str                        # given by a person, else the `title`
    title: str | None                # the planner's name for the model
    prompt: str
    conceptPath: str | None
    conceptSource: ConceptSource
    sheetPath: str | None            # a ready four-view sheet given by the user
    pictures: list[dict[str, Any]]   # {"path", "seconds"}: what the person gave besides, for every step that asks a model
    referencesPath: str | None       # the concept and all of them on one sheet, for the person
    sourceAssetId: str | None        # edit / import: the model to start from
    parts: list[str]                 # edit: selected part names
    inputKind: Literal["concept", "sheet", "text", "edit", "model"]
    assetType: AssetType | None      # None until the split planner chooses it for a new model; then kept
    platform: Literal["pc", "mobile"]
    engines: list[str]
    projectPath: str | None

    # planning
    budget: dict[str, Any]           # category and includeColliders, then measured triangles and per-prototype sampling
    targetLength: float              # metres, longest side of the whole model
    camera: dict[str, Any]           # estimated camera of the concept image
    measurement: dict[str, Any] | None  # explicit foreground window on the original camera frame
    components: Annotated[dict[str, ComponentSpec], merge]
    order: list[str]
    partLimit: int | None            # the limit of part types, when the plan uses all of them
    planNotes: str                   # the AI's own remarks on its plan
    modulePlan: dict[str, Any] | None  # shared palette and structural group titles. "surfaces" instead of "palette" until they are bound
    surfaceMatching: dict[str, Any] # {"key", "versions"} of the assignment begun beside a placement correction
    surfaceMatches: dict[str, Any]  # {"chosen": sample by surface, "own": values of surfaces no sample shows}
    surfaceStudy: dict[str, Any]     # {"palette", "sources", "versions"} by the marks of the independent concept study
    planFeedback: str | None         # what a person wants changed in the plan
    planRound: int
    sheets: Annotated[dict[str, Sheet], replace_sheets]
    projectionSeeds: dict[str, Sheet]  # prior references available for reprojection, never approvals for the new size
    editBaselines: dict[str, Sheet]  # pre-edit sheets of the parts needing a separate target drawing
    redraw: list[str]                # component ids to draw (again)
    pipelineDrawings: bool           # New plans can schedule drawings as explicit building dependencies.
    drawingJobs: list[dict[str, Any]]  # Pinned on handoff to reproduce the dependency graph after a restart.
    manifestPath: str | None         # contracts/manifest.json
    blockout: dict[str, Any]         # {"glbPath", "overlayPath", "iou", "passed", "issues"}
    foregroundEdit: dict[str, Any]
    inspectionVersions: list[dict[str, Any]]
    layoutPrior: dict[str, Any] | None  # previous measured layout during an automatic placement revision

    # high poly
    built: Annotated[dict[str, Part], replace_artifacts]
    rebuild: list[str]               # component ids to build (again)
    workQueue: dict[str, dict[str, Any]]  # unstarted assignments and their own feedback
    planWorkers: Literal["reviewAll", True]  # True in older contracts scheduled only prerequisite reviews early
    draftWorkers: bool               # Separate ready projection builds from members still needing a design answer.
    independentWorkers: bool         # This contract identifies joint sessions explicitly.
    checkEarlyRepairs: bool          # Earlier checkpoints have no child keys for follow-up inspections.
    reviewRevisions: bool            # This revision starts with a dependency plan, never change a pending wait.
    pairReviews: bool                # New contracts can ask about features and registered views in one independent turn.
    earlyViews: list[str]               # exact reports already obtained for this first batch
    stagedViews: dict[str, dict[str, Any]]  # private follow-up evidence for the next publication only
    viewRetries: dict[str, int]      # correction attempts for this batch
    reworks: dict[str, int]          # automatic reworks of a part in the whole run, whoever found the fault
    viewRequests: dict[str, str]     # explicit edits that supersede the pre-edit view
    assemblyFindings: dict[str, list[str]]  # observations on the prior assembly, scoped to the current repairs
    meshComparisons: dict[str, dict[str, Any]]  # approved inputs to re-render during a verified UV precision repair
    finishComparisons: dict[str, dict[str, Any]]  # previous boards for this batch, with identical rendered triangles
    deferredViews: dict[str, dict[str, Any]]  # changed leaf surfaces still awaiting review, never accepted by deferral
    viewBatch: list[str]             # parts whose construction just finished
    buildFeedback: dict[str, str]
    circled: list[str]               # the views on which the person circled what they mean when they sent parts back
    orbitReview: dict[str, Any]      # previous clip and notes, with its exact pictures grouped by component ID
    repaint: dict[str, list]         # approved finish entries to compile without changing geometry
    finishBindings: dict[str, dict[str, str]]  # component to source slot and the distinct local slot replacing it
    finishTransfers: dict[str, list[str]]  # automatic propagation alone, by prototype and bound finish IDs
    finishLocks: dict[str, list]     # parameters selected explicitly by the user across automatic reworks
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
    masterOnly: bool                 # Finish after the reviewed high-poly master has been archived.
    masterReview: dict[str, Any]     # Evidence bound to the exact GLB bytes of a master-only delivery.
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
    sheetPath: str | None            # whole assembly reference
    wholeAsset: bool                # a single explicitly planned unit, with exactly one instance
    conceptPath: str
    conceptSource: ConceptSource
    measurement: dict[str, Any]
    pictures: list[dict[str, Any]]
    prompt: str
    sheet: Sheet
    projectionSeed: Sheet            # a checked drawing of the same part before a change in dimensions
    before: Sheet                    # existing component's pre-edit views, distinct from the drawing of the target
    missingChannel: bool              # a user retried the preflight with no image generator available
    design: dict[str, Any]         # shared style and only the assigned finishes
    round: int


class PartState(TypedDict, total=False):
    """Child run: one component."""

    component: ComponentSpec
    contract: dict[str, Any]
    sheet: Sheet
    conceptPath: str | None
    conceptSource: ConceptSource
    measurement: dict[str, Any]
    pictures: list[dict[str, Any]]
    prompt: str                      # brief for the whole asset, independent of this part's requested change
    assetType: AssetType
    platform: str
    request: str | None              # what this build has to change: an edit, or what the review of the whole found
    feedback: str | None             # what was wrong with the last version of this very run
    refused: dict[str, Any]          # that version: {"attempts", "renders"}
    assemblyComparison: str          # the concept beside the whole model, when its review sent this part back
    circled: list[str]               # the views of the whole model on which the person circled what they mean
    orbitPictures: dict[str, str]    # filename -> PNG of a frame annotated for this component
    start: Literal["shape", "mat", "maps", "uv"]
    previous: Part | None
    dependencyViews: dict[str, str]  # approved evidence for explicitly requested prerequisites
    comparison: str                 # prior comparison for this member alone
    sourceUVReview: str             # failed comparison authorized to ask about recreating generated UVs
    sourceUVChoice: dict            # explicit selection, bound to source, triangle positions and prior reports
    assemblyRevision: int           # Parent review round, zero for first builds and standalone edits
    pairReviews: bool               # Only for new standalone components, never for an edit or a module.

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
