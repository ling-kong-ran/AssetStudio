"""State of the motion graph. Files are referenced by asset id or path; the state only holds small reports."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class MotionState(TypedDict, total=False):
    # Input (completed by `prepare`)
    source: str                     # "motion" | "text" | "preset" | "video" | "generated_video"
    name: str
    motionId: str
    prompt: str
    provider: str                   # "auto" | "design" | "local_neural" | "cloud_api"
    style: str | None
    presetId: str
    videoPrompt: str
    pictures: list[dict[str, Any]]  # what the person sent along with `prompt` or `videoPrompt` (references.workshop_pictures)
    videoPath: str
    seconds: int
    videoMedia: dict[str, Any]
    footLock: bool
    mocapBackend: str               # "auto" | "mediapipe_3d_savgol" | "gvhmr"
    rootMotionMode: str             # "auto" | "world" | "in_place" | "relative_hips"
    clean: bool | dict[str, Any] | None
    modelId: str | None             # the character to retarget onto; without it the motion is audited on the mannequin
    mannequin: str | None           # explicit mannequin ("female" | "male") when auditing a meshless clip
    retarget: dict[str, Any]        # options of POST /production/motion/retarget
    clips: list[dict[str, Any]]     # more clips to pack with this one
    packName: str | None
    export: dict[str, Any] | None   # options of POST /production/motion/export; None: not asked for
    # Progress
    plan: dict[str, Any]            # what the prompt was understood as
    motion: dict[str, Any]          # {"assetId", "name", "how"}: the clip that is being polished
    cleaned: dict[str, Any] | None  # post-mocap cleaning report (before/after kinematics)
    qualityReport: dict[str, Any]   # kinematic metrics snapshot
    rigged: dict[str, Any]          # {"assetId", "name", "retargeted", "params"}: what the audit looks at
    audit: dict[str, Any]
    attempt: int                    # retargets done
    round: int                      # rework rounds done
    retargetOverrides: dict[str, Any]
    fixPlan: dict[str, Any] | None
    repaired: bool                  # the character's rig was repaired once already
    cleanedAgain: bool              # this very clip was cleaned after an audit, so cleaning cannot answer it any more
    feedback: list[dict[str, Any]]  # notes of the person per frame, kept for the doubt list
    packed: dict[str, Any] | None
    exported: dict[str, Any] | None
    passed: bool
    history: Annotated[list[dict[str, Any]], operator.add]
