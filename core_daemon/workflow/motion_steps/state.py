"""State of the motion graph. Files are referenced by asset id or path; the state only holds small reports."""

from __future__ import annotations

import operator
from typing import Annotated, Any

from ..workshop_steps import WorkshopState


class MotionState(WorkshopState, total=False):
    # Input (completed by `prepare`)
    name: str | None
    pictures: list[dict[str, Any]]  # {"path", "seconds"}: references; None for a still
    videos: list[dict[str, str]]    # {"path", "name", "kind"}: their movement is taken over as clips
    referencesPath: str | None
    assetId: str | None             # the motion to change
    mark: dict[str, Any] | None     # all that may change in it (motion_design/limit.py); None: the whole motion
    second: float | None            # what the person was looking at
    modelId: str | None             # the character the motion is put on; without one it is checked on the mannequin
    deliver: dict[str, Any] | None  # a motion to check and hand over: "assetId", and what `prepare` lists as DELIVER
    # Designing
    under: str | None               # the motion the person's pose keys lie on, of one that has some
    design: dict[str, Any] | None
    sources: dict[str, dict[str, str]]  # clips the design may take besides those that ship with the app
    facts: dict[str, dict[str, Any]]    # what is measured of them
    given: dict[str, Any] | None    # pictures of the motion to change
    motion: dict[str, Any]          # {"name", "category"}
    plan: dict[str, Any]
    sections: dict[str, Any] | None  # shared design, interval ownership, dependencies and completed keys
    sectionJob: dict[str, Any]  # only in a child planning run
    sectionPictures: list[dict[str, Any]]
    sectionReview: dict[str, Any]  # file identity of explicitly annotated pictures
    selectedSections: list[dict[str, Any]] | None
    sectionResult: dict[str, Any]
    request: str                    # what was asked for first; `change` is what is asked for now
    change: str
    automaticReview: bool           # review action or automatic review, distinct from any text a person enters
    beyond: str | None              # why the design had to change more than the mark, if it had to
    looked: bool                    # the model has seen the current design
    preview: dict[str, Any]
    previousPath: str | None
    previousClip: dict[str, Any] | None  # last version the person sent back
    frameNotes: list[dict[str, Any]]  # on that exact version and frame clock
    rounds: int
    goto: str
    delivered: dict[str, Any]
    # Checking and handing over
    clip: dict[str, Any]            # {"assetId", "name", "how"}: the clip that is being polished
    rigged: dict[str, Any]          # {"assetId", "name", "retargeted", "params"}: what the audit looks at
    audit: dict[str, Any]
    attempt: int                    # retargets done
    auditRound: int                 # rework rounds done
    retargetOverrides: dict[str, Any]
    fixPlan: dict[str, Any] | None
    repaired: bool                  # the character's rig was repaired once already
    cleanedAgain: bool              # this very clip was cleaned after an audit, so cleaning cannot answer it any more
    feedback: list[dict[str, Any]]  # notes of the person per frame, kept for the doubt list
    packed: dict[str, Any] | None
    exported: dict[str, Any] | None
    history: Annotated[list[dict[str, Any]], operator.add]
